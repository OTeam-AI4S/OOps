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
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    compact_shape,
    empty_contiguous,
    empty_with_dependencies,
    needs_grad,
    plain_tensor_call,
    restore_compact_gradients,
)

from ..native import native_layer_norm_bias_vjp, native_layer_norm_vjp
from . import generic
from .schedule import LayerNormPlan


def triton_layer_norm(
    input: Tensor, weight: Tensor | None, bias: Tensor | None, eps: float, *, normalized_ndim: int = 1
) -> Tensor:
    if statically_known_true(input.numel() == 0):
        return empty_with_dependencies(
            empty_contiguous(input.shape, device=input.device, dtype=input.dtype), input, weight, bias
        )
    operands = tuple(tensor for tensor in (input, weight, bias) if tensor is not None)
    if plain_tensor_call(*operands) and normalized_ndim == 1:
        if input.is_neg():
            input = input.resolve_neg()
        if needs_grad(*operands):
            return _EagerLayerNorm.apply(input, weight, bias, eps)
        return generic._forward(input, weight, bias, eps)
    return _layer_norm_forward(input, weight, bias, eps, normalized_ndim)


def triton_layer_norm_backward(
    grad_output: Tensor,
    input: Tensor,
    weight: Tensor | None,
    bias: Tensor | None,
    mean: Tensor | None,
    rstd: Tensor | None,
    eps: float,
    need_grad_input: bool,
    need_grad_weight: bool,
    need_grad_bias: bool,
    *,
    plan: LayerNormPlan | None = None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    if plan is None:
        grad_input, grad_weight, grad_bias = _layer_norm_backward(
            grad_output,
            input,
            weight,
            bias,
            mean,
            rstd,
            eps,
            input.dtype,
            need_grad_input,
            need_grad_weight,
            need_grad_bias,
        )
        grad_weight, grad_bias = restore_compact_gradients(
            (grad_weight, grad_bias), (weight, bias), torch.sym_min(1, grad_output.numel())
        )
        return grad_input, grad_weight, grad_bias
    return generic._run_backward(
        grad_output,
        input,
        weight,
        bias,
        mean,
        rstd,
        eps,
        need_grad_input,
        need_grad_weight,
        need_grad_bias,
        plan=plan,
    )


@torch.library.custom_op("oops::_layer_norm_affine_forward", mutates_args=(), device_types="cuda")
def _layer_norm_forward(
    input: Tensor, weight: Tensor | None, bias: Tensor | None, eps: float, normalized_ndim: int
) -> Tensor:
    if normalized_ndim == 1:
        return generic._forward(input, weight, bias, eps)
    return generic._forward(input.flatten(-normalized_ndim), weight, bias, eps).reshape(input.shape)


# input_dtype records the activation dtype even when a bias-only VJP uses a wider placeholder.
_LAYER_NORM_BACKWARD_SCHEMA = (
    "(Tensor grad_output, Tensor input, Tensor? weight, Tensor? bias, Tensor? mean, Tensor? rstd, float eps, "
    "ScalarType input_dtype, bool need_grad_input, bool need_grad_weight, bool need_grad_bias, int normalized_ndim=1) "
    "-> (Tensor?, Tensor?, Tensor?)"
)


@torch.library.custom_op(
    "oops::_layer_norm_affine_backward",
    mutates_args=(),
    device_types="cuda",
    schema=_LAYER_NORM_BACKWARD_SCHEMA,
)
def _layer_norm_backward(
    grad_output: Tensor,
    input: Tensor,
    weight: Tensor | None,
    bias: Tensor | None,
    mean: Tensor | None,
    rstd: Tensor | None,
    eps: float,
    input_dtype: torch.dtype,
    need_grad_input: bool,
    need_grad_weight: bool,
    need_grad_bias: bool,
    normalized_ndim: int = 1,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    input_shape = input.shape
    if normalized_ndim != 1:
        grad_output = grad_output.flatten(-normalized_ndim)
        input = input.flatten(-normalized_ndim) if need_grad_input or need_grad_weight else grad_output
    dx, dw, db = generic._backward(
        grad_output,
        input,
        weight,
        bias,
        mean,
        rstd,
        eps,
        input_dtype,
        need_grad_input,
        need_grad_weight,
        need_grad_bias,
    )
    return dx.reshape(input_shape) if dx is not None and normalized_ndim != 1 else dx, dw, db


@torch.library.register_fake(_layer_norm_forward)
def _layer_norm_forward_fake(
    input: Tensor,
    weight: Tensor | None,
    bias: Tensor | None,
    eps: float,
    normalized_ndim: int,
) -> Tensor:
    return empty_contiguous(input.shape, device=input.device, dtype=input.dtype)


@torch.library.register_fake(_layer_norm_backward)
def _layer_norm_backward_fake(
    grad_output: Tensor,
    input: Tensor,
    weight: Tensor | None,
    bias: Tensor | None,
    mean: Tensor | None,
    rstd: Tensor | None,
    eps: float,
    input_dtype: torch.dtype,
    need_grad_input: bool,
    need_grad_weight: bool,
    need_grad_bias: bool,
    normalized_ndim: int = 1,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    generic._validate_layer_norm_backward_input(input, input_dtype, need_grad_input, need_grad_weight)
    del mean, rstd, eps
    live = torch.sym_min(1, grad_output.numel())
    return (
        empty_contiguous(input.shape, device=input.device, dtype=input.dtype) if need_grad_input else None,
        weight.new_empty(compact_shape(weight.shape, live)) if need_grad_weight and weight is not None else None,
        bias.new_empty(compact_shape(bias.shape, live)) if need_grad_bias and bias is not None else None,
    )


def _setup_context(
    ctx,
    inputs: tuple[Tensor, Tensor | None, Tensor | None, float, int],
    output: Tensor,
    *,
    source_input: Tensor | None = None,
) -> None:
    del output
    input, weight, bias, eps, ctx.normalized_ndim = inputs
    need_grad_input, need_grad_weight, need_grad_bias = ctx.needs_input_grad[:3]
    save_input = need_grad_input or need_grad_weight
    ctx.bias_metadata = None
    if save_input:
        version = source_input.detach()[:0] if source_input is not None and source_input is not input else None
        ctx.save_for_backward(input, weight, bias, version)
    elif need_grad_bias and bias is not None:
        ctx.bias_metadata = (bias.shape, bias.dtype)
    ctx.eps = eps
    ctx.input_dtype = input.dtype
    ctx.need_grad_input = need_grad_input
    ctx.need_grad_weight = need_grad_weight
    ctx.need_grad_bias = need_grad_bias


def _backward_operands(ctx, grad_output):
    if ctx.bias_metadata is not None:
        shape, dtype = ctx.bias_metadata
        bias = torch.empty((), device=grad_output.device, dtype=dtype).expand(shape)
        return grad_output, None, bias
    input, weight, bias, _version = ctx.saved_tensors
    return input, weight, bias


def _higher_order_backward(ctx, grad_output: Tensor) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    if ctx.bias_metadata is not None:
        shape, dtype = ctx.bias_metadata
        return None, None, native_layer_norm_bias_vjp(grad_output, shape, dtype, ctx.normalized_ndim)
    input, weight, bias, _version = ctx.saved_tensors
    return native_layer_norm_vjp(
        grad_output,
        input,
        weight,
        bias,
        generic._layer_norm_epsilon(ctx.eps, ctx.input_dtype),
        ctx.normalized_ndim,
        (ctx.need_grad_input, ctx.need_grad_weight, ctx.need_grad_bias),
    )


def _backward(ctx, grad_output: Tensor):
    if grad_output is None:
        return None, None, None, None, None
    if torch.is_grad_enabled():
        grad_input, grad_weight, grad_bias = _higher_order_backward(ctx, grad_output)
        return grad_input, grad_weight, grad_bias, None, None
    input, weight, bias = _backward_operands(ctx, grad_output)
    grad_input, grad_weight, grad_bias = _layer_norm_backward(
        grad_output,
        input,
        weight,
        bias,
        None,
        None,
        ctx.eps,
        ctx.input_dtype,
        ctx.need_grad_input,
        ctx.need_grad_weight,
        ctx.need_grad_bias,
        ctx.normalized_ndim,
    )
    grad_weight, grad_bias = restore_compact_gradients(
        (grad_weight, grad_bias), (weight, bias), torch.sym_min(1, grad_output.numel())
    )
    return grad_input, grad_weight, grad_bias, None, None


torch.library.register_autograd(_layer_norm_forward, _backward, setup_context=_setup_context)


# Resolve logical negative views in the CUDA preparation that reads their values.
_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in ("_layer_norm_affine_forward", "_layer_norm_affine_backward"):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)


class _EagerLayerNorm(torch.autograd.Function):

    @staticmethod
    def forward(ctx, input: Tensor, weight: Tensor | None, bias: Tensor | None, eps: float) -> Tensor:
        output = generic._forward(input, weight, bias, eps)
        _setup_context(ctx, (input, weight, bias, eps, 1), output)
        ctx.plan = generic.resolve_layer_norm_backward_plan(
            input,
            full_backward=all(ctx.needs_input_grad[:3]),
            dtype=input.dtype,
        )
        return output

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        if grad_output is None:
            return None, None, None, None
        if torch.is_grad_enabled():
            return *_higher_order_backward(ctx, grad_output), None
        input, weight, bias = _backward_operands(ctx, grad_output)
        grads = generic._run_backward(
            grad_output,
            input,
            weight,
            bias,
            None,
            None,
            ctx.eps,
            ctx.need_grad_input,
            ctx.need_grad_weight,
            ctx.need_grad_bias,
            plan=ctx.plan,
        )
        return *grads, None
