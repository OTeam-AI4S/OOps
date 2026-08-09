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
import triton
import triton.language as tl
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true


def _prepare_distogram_input(value: Tensor) -> tuple[Tensor, list[int]]:
    if not torch.compiler.is_compiling() and type(value) in (Tensor, torch.nn.Parameter) and value.is_contiguous():
        return value, []
    axes = [
        axis
        for axis, (size, stride) in enumerate(zip(value.shape, value.stride(), strict=True))
        if statically_known_true(stride == 0) and statically_known_true(size > 1)
    ]
    if axes and statically_known_true(value.numel() > 0):
        return value, axes
    return value.contiguous(), []


def _distogram_compact_view(value: Tensor, axes: list[int]) -> Tensor:
    for axis in axes:
        value = value.narrow(axis, 0, 1)
    return value


def _distogram_strides(value: Tensor) -> tuple[int, ...] | None:
    return None if value.is_contiguous() else value.stride()


@triton.jit
def _pair_offset(row, batch, query, key, width, strides: tl.constexpr):
    if strides is None:
        offset = row * width
    else:
        offset = batch.to(tl.int64) * strides[0] + query.to(tl.int64) * strides[1] + key.to(tl.int64) * strides[2]
    return offset


@triton.jit
def _token_offset(batch, token, tokens, strides: tl.constexpr):
    if strides is None:
        offset = batch * tokens + token
    else:
        offset = batch.to(tl.int64) * strides[0] + token.to(tl.int64) * strides[1]
    return offset
