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

from contextlib import nullcontext

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    STANDARD_FLOAT_DTYPES,
    cuda_autocast_target_dtype,
    is_compiling,
    prepare_cuda_autocast_operands,
    resolve_neg_for_layout,
)


def _deferred_autocast_dtype(features: Tensor, basis: Tensor, weights: Tensor, *, symbolic: bool) -> torch.dtype | None:
    dtype = cuda_autocast_target_dtype(features)
    operands: tuple[Tensor, ...] = (features, basis, weights)
    if dtype is None or any(
        value.layout is not torch.strided or value.dtype not in STANDARD_FLOAT_DTYPES for value in operands
    ):
        return None
    if all(value.dtype == dtype for value in operands):
        return None
    if symbolic or any(statically_known_true(value.numel() == 0) for value in operands):
        return dtype
    return None


def _prepare_native_autocast_operands(
    features: Tensor,
    basis: Tensor,
    weights: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    operands: tuple[Tensor, ...] = (features, basis, weights)
    dtype = cuda_autocast_target_dtype(features)
    if is_compiling() and dtype is not None:
        operands = tuple(
            resolve_neg_for_layout(value) if value.dtype in STANDARD_FLOAT_DTYPES and value.dtype != dtype else value
            for value in operands
        )
    prepared = prepare_cuda_autocast_operands(features, operands)
    return prepared[0], prepared[1], prepared[2]


def _cpu_autocast_dtype(value: Tensor) -> torch.dtype | None:
    return torch.get_autocast_dtype("cpu") if value.device.type == "cpu" and torch.is_autocast_enabled("cpu") else None


def _cpu_autocast_context(dtype: torch.dtype | None):
    return torch.autocast("cpu", dtype=dtype, cache_enabled=False) if dtype is not None else nullcontext()
