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
from collections.abc import Sequence
from contextlib import nullcontext

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.nn import functional as F

from oops.runtime import (
    STANDARD_FLOAT_DTYPES,
    broadcast_shapes,
    cast_floating_tensor,
    cuda_autocast_target_dtype,
    forward_mode_active,
    independent_grad_views,
    native_autograd,
    zeros_with_dependency,
)


def native_adaptive_layer_norm(
    input: Tensor,
    conditioning: Tensor,
    projection_weight: Tensor,
    scale_bias: Tensor,
    norm_weight: Tensor | None,
    *,
    input_norm_shape: tuple[int, ...],
    conditioning_norm_shape: tuple[int, ...],
    hidden_size: int,
    conditioning_size: int,
    input_norm_eps: float = 1e-5,
    conditioning_norm_eps: float = 1e-5,
) -> Tensor:
    operands = (input, conditioning, projection_weight, scale_bias, norm_weight)
    output_shape = None
    if (
        statically_known_true((input.numel() == 0) | (conditioning.numel() == 0))
        and not forward_mode_active(*operands)
        and all(value is None or value.layout is torch.strided for value in operands)
        and input_norm_shape == (hidden_size,)
        and conditioning_norm_shape == (conditioning_size,)
        and projection_weight.ndim == 2
        and statically_known_true(projection_weight.shape[0] == 2 * hidden_size)
        and statically_known_true(projection_weight.shape[1] == conditioning_size)
        and scale_bias.ndim == 1
        and statically_known_true(scale_bias.shape[0] == hidden_size)
        and (
            norm_weight is None
            or (norm_weight.ndim == 1 and statically_known_true(norm_weight.shape[0] == conditioning_size))
        )
        and input.ndim > 0
        and conditioning.ndim > 0
        and statically_known_true(input.shape[-1] == hidden_size)
        and statically_known_true(conditioning.shape[-1] == conditioning_size)
    ):
        leading = broadcast_shapes(input.shape[:-1], conditioning.shape[:-1], symbolic=True)
        if statically_known_true(hidden_size == 0) or statically_known_true(math.prod(leading) == 0):
            output_shape = (*leading, hidden_size)
            input = zeros_with_dependency(input, (0, 0))
            conditioning = zeros_with_dependency(conditioning, (0, 0))
            projection_weight = zeros_with_dependency(projection_weight, (0, 0))
            scale_bias = zeros_with_dependency(scale_bias, (0,))
            if norm_weight is not None:
                norm_weight = zeros_with_dependency(norm_weight, (0,))
            operands = (input, conditioning, projection_weight, scale_bias, norm_weight)
            input_norm_shape = conditioning_norm_shape = (0,)
            hidden_size = 0

    autocast_dtype = cuda_autocast_target_dtype(input)
    prepare_autocast = autocast_dtype is not None and all(
        value is None or value.dtype in STANDARD_FLOAT_DTYPES for value in operands
    )
    if prepare_autocast:
        assert autocast_dtype is not None
        input = cast_floating_tensor(input, autocast_dtype, input.device)
        conditioning = cast_floating_tensor(conditioning, autocast_dtype, input.device)
        projection_weight = cast_floating_tensor(projection_weight, autocast_dtype, input.device)
        scale_bias = cast_floating_tensor(scale_bias, autocast_dtype, input.device)
        if norm_weight is not None:
            norm_weight = cast_floating_tensor(norm_weight, autocast_dtype, input.device)
    with torch.autocast("cuda", enabled=False) if prepare_autocast else nullcontext():
        normalized = F.layer_norm(input, input_norm_shape, eps=input_norm_eps)
        normalized_conditioning = F.layer_norm(
            conditioning, conditioning_norm_shape, norm_weight, eps=conditioning_norm_eps
        )
        projected = F.linear(normalized_conditioning, projection_weight)
        scale, shift = projected.split((hidden_size, hidden_size), dim=-1)
        output = torch.sigmoid(scale + scale_bias) * normalized + shift
    return output if output_shape is None else output.reshape(output_shape)


def native_adaptive_layer_norm_vjp(
    grad: Tensor,
    operands: tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None],
    input_norm_eps: float,
    conditioning_norm_eps: float,
    needs: Sequence[bool],
    *,
    deferred_dtype: torch.dtype | None = None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    effective_needs = tuple(bool(need and value is not None) for value, need in zip(operands, needs, strict=True))
    if not any(effective_needs):
        return (None, None, None, None, None)
    with native_autograd(), torch.autocast("cuda", enabled=False):
        leaves = tuple(
            value.detach().requires_grad_() if need and value is not None and not value.requires_grad else value
            for value, need in zip(operands, effective_needs, strict=True)
        )
        views = independent_grad_views(leaves, effective_needs)
        active = tuple(value for value, need in zip(views, effective_needs, strict=True) if need and value is not None)
        x, c, w, b, n = views
        assert x is not None and c is not None and w is not None and b is not None
        if deferred_dtype is not None:
            x = x.to(deferred_dtype)
            c = c.to(deferred_dtype)
            w = w.to(deferred_dtype)
            b = b.to(deferred_dtype)
            n = None if n is None else n.to(deferred_dtype)
        hidden_size = x.shape[-1]
        conditioning_size = c.shape[-1]
        output = native_adaptive_layer_norm(
            x,
            c,
            w,
            b,
            n,
            input_norm_shape=(hidden_size,),
            conditioning_norm_shape=(conditioning_size,),
            hidden_size=hidden_size,
            conditioning_size=conditioning_size,
            input_norm_eps=input_norm_eps,
            conditioning_norm_eps=conditioning_norm_eps,
        )
        gradients = iter(torch.autograd.grad(output, active, grad, create_graph=True, materialize_grads=True))
    dx, dc, dw, db, dn = (next(gradients).contiguous() if need else None for need in effective_needs)
    return dx, dc, dw, db, dn
