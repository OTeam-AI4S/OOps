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

from oops.runtime import (
    STANDARD_FLOAT_DTYPES,
    cuda_autocast_target_dtype,
    require_cuda,
    require_no_forward_mode,
    require_same_device,
    require_shape,
    require_shape_match,
    require_strided,
    unsupported,
)


def _validate_operands(
    operator: str,
    input: Tensor,
    weights: tuple[Tensor, Tensor, Tensor],
    *,
    grouped: bool,
) -> torch.dtype:
    require_no_forward_mode(operator, input, *weights)
    require_cuda(operator, input, *weights)
    require_same_device(operator, input, *weights)
    require_strided(operator, input, *weights)
    if grouped and input.ndim != 2:
        raise ValueError(f"{operator} packed input must have shape (M, C)")
    if weights[0].ndim != (3 if grouped else 2):
        raise ValueError(f"{operator} gate_weight must have rank {3 if grouped else 2}")
    hidden, channels = weights[0].shape[-2:]
    prefix = weights[0].shape[:-2]
    require_shape(channels == input.shape[-1], f"{operator} input and projection channels must match")
    for name, weight, shape in zip(
        ("gate_weight", "up_weight", "down_weight"),
        weights,
        ((*prefix, hidden, channels), (*prefix, hidden, channels), (*prefix, channels, hidden)),
        strict=True,
    ):
        require_shape_match(weight.shape, shape, f"{operator} {name} shape must match the projection widths")
    autocast_dtype = cuda_autocast_target_dtype(input)
    if input.dtype not in STANDARD_FLOAT_DTYPES:
        raise unsupported(operator, "requires float16, bfloat16, or float32", dtype=input.dtype)
    if any(
        weight.dtype not in STANDARD_FLOAT_DTYPES if autocast_dtype is not None else weight.dtype != input.dtype
        for weight in weights
    ):
        raise unsupported(operator, "projection dtypes must match input outside CUDA autocast")
    return input.dtype if autocast_dtype is None else autocast_dtype
