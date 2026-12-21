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
from danling.tensors import NestedTensor
from torch import Tensor

from oops.runtime import (
    is_compiling,
    require_same_device,
    require_strided,
    unsupported,
)

from .layout import fast_broadcast_shapes
from .native import _linear_flat_bottom_derivative_native, _linear_flat_bottom_energy_native
from .triton import triton_linear_flat_bottom_derivative, triton_linear_flat_bottom_energy

_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _validate_linear_flat_bottom(
    operator: str,
    value: Tensor,
    slope: Tensor,
    lower_bound: Tensor,
    upper_bound: Tensor,
) -> None:
    operands = (value, slope, lower_bound, upper_bound)
    if not all(isinstance(operand, Tensor) for operand in operands):
        raise TypeError(f"{operator} operands must be tensors")
    if any(isinstance(operand, NestedTensor) or operand.is_nested for operand in operands):
        raise unsupported(operator, "requires dense strided tensor operands")
    require_strided(operator, *operands)
    for operand in operands:
        if operand.dtype not in _FLOAT_DTYPES:
            raise unsupported(operator, "requires float16/bfloat16/float32/float64 operands", dtype=operand.dtype)
    if any(operand.dtype != value.dtype for operand in operands[1:]):
        raise ValueError(f"{operator} operands must share one dtype")
    require_same_device(operator, value, *operands[1:])
    if value.device.type not in ("cpu", "cuda"):
        raise unsupported(operator, "requires CPU or CUDA tensors", device=value.device)
    if not is_compiling():
        fast_broadcast_shapes(*(operand.shape for operand in operands))


def _linear_flat_bottom_energy_unchecked(
    value: Tensor,
    slope: Tensor,
    lower_bound: Tensor,
    upper_bound: Tensor,
) -> Tensor:
    if value.is_cuda:
        return triton_linear_flat_bottom_energy(value, slope, lower_bound, upper_bound)
    return _linear_flat_bottom_energy_native(value, slope, lower_bound, upper_bound)


def _linear_flat_bottom_derivative_unchecked(
    value: Tensor,
    slope: Tensor,
    lower_bound: Tensor,
    upper_bound: Tensor,
) -> Tensor:
    if value.is_cuda:
        return triton_linear_flat_bottom_derivative(value, slope, lower_bound, upper_bound)
    return _linear_flat_bottom_derivative_native(value, slope, lower_bound, upper_bound)
