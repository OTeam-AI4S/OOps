# OOps
# Copyright (C) 2026-Present  Valhalla Technology

# This file is part of OOps.

# OOps is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# any later version.

# OOps is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://oops.valtech.ai/about/license-faq/>.

from __future__ import annotations

import torch
from torch import Tensor
from torch._prims_common import is_contiguous
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import copy_cuda_operand


def _check_symbolic_conditioning_layout(input: Tensor, conditioning: Tensor) -> bool:
    dimensions = input.dim()
    if dimensions != conditioning.dim():
        return False

    for index, (input_size, conditioning_size) in enumerate(
        zip(input.shape[:-1], conditioning.shape[:-1], strict=True)
    ):
        matches = input_size == conditioning_size
        if dimensions >= 3 and index == dimensions - 3:
            torch._check((conditioning_size == 1) | matches)
        else:
            torch._check(matches)
    return True


def _conditioning_broadcast_descriptor(input: Tensor, conditioning: Tensor) -> tuple[bool, int, int] | None:
    dimensions = input.dim()
    if dimensions != conditioning.dim():
        return None

    shared = False
    for axis, (size, cond_size) in enumerate(zip(input.shape[:-1], conditioning.shape[:-1], strict=True)):
        if statically_known_true(size == cond_size):
            continue
        if axis != dimensions - 3 or not statically_known_true(cond_size == 1):
            return None
        shared = True

    return (True, input.shape[-3], input.shape[-2]) if shared else (False, 1, 1)


def _resolve_adaptive_layer_norm_operands(input, conditioning, weight, bias, norm_weight):
    return tuple(
        value if value is None or not value.is_neg() else value.resolve_neg()
        for value in (input, conditioning, weight, bias, norm_weight)
    )


def _prepare_adaptive_layer_norm_operands(input, conditioning, weight, bias, norm_weight, dtype, *, tracing=False):
    prepared = []
    for value in (input, conditioning, weight, bias, norm_weight):
        if value is None:
            prepared.append(None)
        elif tracing:
            prepared.append(
                value
                if value.dtype == dtype and is_contiguous(value, false_if_dde=True)
                else _prepare_traced_operand(value, dtype)
            )
        elif value.dtype == dtype:
            prepared.append(value.contiguous())
        else:
            memory_format = torch.preserve_format if value.is_contiguous() else torch.contiguous_format
            prepared.append(value.to(dtype, memory_format=memory_format))
    return tuple(prepared)


@torch.compiler.allow_in_graph
def _prepare_traced_operand(value: Tensor, dtype: torch.dtype) -> Tensor:
    if value.is_neg():
        return copy_cuda_operand(value, dtype)
    return value.to(dtype).contiguous()
