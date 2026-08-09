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

import math
from collections.abc import Iterable

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    can_collapse_as_view,
    copy_cuda_operand,
    flatten_cuda_operand,
    require_no_forward_mode,
    require_same_device,
    require_shape_match,
    require_strided,
    unsupported,
)

from .triton import supports_layer_norm, triton_layer_norm


def _layer_norm_dense(
    input: Tensor,
    normalized_shape: int | Iterable[int],
    weight: Tensor | None,
    bias: Tensor | None,
    eps: float,
) -> Tensor:
    require_no_forward_mode("layer_norm", input, weight, bias)
    require_same_device("layer_norm", input, weight, bias)
    require_strided("layer_norm", input, weight, bias)

    shape = _iter_shape(normalized_shape)
    if not shape or len(shape) > input.dim():
        raise ValueError("layer_norm normalized_shape must match trailing input dimensions")

    require_shape_match(
        input.shape[-len(shape) :], shape, "layer_norm normalized_shape must match trailing input dimensions"
    )
    for affine in (weight, bias):
        if affine is not None:
            require_shape_match(affine.shape, shape, "layer_norm affine shapes must match normalized_shape")
    normalized_size = math.prod(shape)
    if not supports_layer_norm(
        input,
        normalized_size,
        weight,
        bias,
        allow_empty=True,
        affine_shape=shape,
        autocast_affine=input.is_cuda and torch.is_autocast_enabled("cuda"),
    ):
        raise unsupported(
            "layer_norm",
            "requires a CUDA floating activation with matching affine parameters",
            input_dtype=input.dtype,
            device=input.device,
            normalized_size=normalized_size,
            weight_dtype=None if weight is None else weight.dtype,
            bias_dtype=None if bias is None else bias.dtype,
        )

    if len(shape) == 1 or statically_known_true(input.numel() == 0):
        return triton_layer_norm(input, weight, bias, eps)
    weight = None if weight is None else flatten_cuda_operand(weight, 0, -1)
    bias = None if bias is None else flatten_cuda_operand(bias, 0, -1)
    if torch.compiler.is_compiling():
        if can_collapse_as_view(input, input.ndim - len(shape), input.ndim):
            return triton_layer_norm(input, weight, bias, eps, normalized_ndim=len(shape))
        flattened = copy_cuda_operand(input, input.dtype).flatten(-len(shape))
    else:
        flattened = flatten_cuda_operand(input, -len(shape), -1)
    return triton_layer_norm(flattened, weight, bias, eps).reshape(input.shape)


def _iter_shape(normalized_shape: int | Iterable[int]) -> tuple[int, ...]:
    return (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
