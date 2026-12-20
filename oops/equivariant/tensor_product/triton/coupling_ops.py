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

from math import prod

import torch
from torch import Tensor
from torch._C import _functorch
from torch.fx.experimental.symbolic_shapes import guard_or_false

from oops.runtime import (
    STANDARD_FLOAT_DTYPES,
    broadcast_shapes,
    empty_with_dependencies,
    forward_mode_active,
    functorch_transforms_active,
    independent_grad_views,
    is_compiling,
    native_autograd,
    needs_grad,
    plain_tensor_call,
    resolve_neg_for_layout,
)

from ..layout import (
    _coupling_output_channels,
    _coupling_weight_trailing_ndim,
    _pack_coupling_operand,
    _restore_coupling_gradient,
)
from ..native import _coupling_tensor_product_native
from . import coupling_generic

_SUPPORTED_CUDA_DTYPES = (*STANDARD_FLOAT_DTYPES, torch.float64)


def _higher_order_grad_active() -> bool:
    if not functorch_transforms_active():
        return torch.is_grad_enabled()
    return sum(item.key() == _functorch.TransformType.Grad for item in _functorch.get_interpreter_stack()) > 1


def supports_coupling_tensor_product(
    left: Tensor,
    right: Tensor,
    coefficients: Tensor,
    weights: Tensor | None,
) -> bool:
    if not left.is_cuda:
        return False
    operands = (left, right, coefficients) if weights is None else (left, right, coefficients, weights)
    return all(operand.layout is torch.strided and operand.dtype in _SUPPORTED_CUDA_DTYPES for operand in operands)


def triton_coupling_tensor_product(
    left: Tensor,
    right: Tensor,
    coefficients: Tensor,
    *,
    connection_mode: str,
    weights: Tensor | None,
    scale: float,
    input_precision: str,
    native_matmul_state: int,
    leading: tuple[int, ...],
    output_channels: int,
) -> Tensor:
    output_dim = coefficients.shape[-1]
    output_shape = (*leading, output_channels, output_dim)
    operands = (left, right, coefficients) if weights is None else (left, right, coefficients, weights)
    if (
        guard_or_false(output_channels == 0)
        or guard_or_false(output_dim == 0)
        or guard_or_false(left.shape[-2] == 0)
        or guard_or_false(left.shape[-1] == 0)
        or guard_or_false(right.shape[-2] == 0)
        or guard_or_false(right.shape[-1] == 0)
        or any(guard_or_false(size == 0) for size in leading)
    ):
        if connection_mode in ("uvw", "uuw") and weights is not None:
            coupling_generic._require_coupling_precision(left.dtype, input_precision, native_matmul_state)
        zero = torch.zeros((), device=left.device, dtype=left.dtype)
        zero = empty_with_dependencies(zero, *operands)
        return zero.pow(len(operands)).expand(output_shape).clone()

    if not plain_tensor_call(*operands):
        weights_placeholder = left.new_empty(0) if weights is None else weights
        return _coupling_tensor_product_forward(
            left,
            right,
            coefficients,
            weights_placeholder,
            weights is not None,
            connection_mode,
            float(scale),
            input_precision,
            native_matmul_state,
        )

    if needs_grad(*operands):
        return _EagerCouplingTensorProduct.apply(
            left,
            right,
            coefficients,
            weights,
            connection_mode,
            float(scale),
            input_precision,
            native_matmul_state,
            leading,
            output_channels,
        )

    batches = prod(leading)
    weights_trailing_ndim = _coupling_weight_trailing_ndim(connection_mode)
    packed_left = _pack_coupling_operand(left, 2, leading, batches)
    packed_right = _pack_coupling_operand(right, 2, leading, batches)
    packed_weights = (
        _pack_coupling_operand(weights, weights_trailing_ndim, leading, batches) if weights is not None else None
    )
    output = coupling_generic._run_forward(
        packed_left,
        packed_right,
        coefficients,
        packed_weights,
        connection_mode,
        float(scale),
        input_precision,
        native_matmul_state,
        verify_precision=False,
    )
    return output.reshape(output_shape)


@torch.library.custom_op("oops::_coupling_tensor_product_forward", mutates_args=(), device_types="cuda")
def _coupling_tensor_product_forward(
    left: Tensor,
    right: Tensor,
    coefficients: Tensor,
    weights: Tensor,
    has_weights: bool,
    connection_mode: str,
    scale: float,
    input_precision: str,
    native_matmul_state: int,
) -> Tensor:
    weights_trailing_ndim = _coupling_weight_trailing_ndim(connection_mode)
    prefixes = (
        (left.shape[:-2], right.shape[:-2])
        if not has_weights
        else (left.shape[:-2], right.shape[:-2], weights.shape[:-weights_trailing_ndim])
    )
    leading = tuple(torch.broadcast_shapes(*prefixes))
    batches = prod(leading)
    output_channels = _coupling_output_channels(
        connection_mode,
        left.shape[-2],
        right.shape[-2],
        weights.shape[-1] if has_weights else None,
    )
    output_dim = coefficients.shape[-1]
    if (
        batches == 0
        or left.numel() == 0
        or right.numel() == 0
        or coefficients.numel() == 0
        or (has_weights and weights.numel() == 0)
    ):
        if connection_mode in ("uvw", "uuw") and has_weights:
            coupling_generic._require_coupling_precision(left.dtype, input_precision, native_matmul_state)
        return torch.zeros((*leading, output_channels, output_dim), dtype=left.dtype, device=left.device)
    packed_left = _pack_coupling_operand(left, 2, leading, batches)
    packed_right = _pack_coupling_operand(right, 2, leading, batches)
    packed_weights = _pack_coupling_operand(weights, weights_trailing_ndim, leading, batches) if has_weights else None
    output = coupling_generic._run_forward(
        packed_left,
        packed_right,
        coefficients,
        packed_weights,
        connection_mode,
        scale,
        input_precision,
        native_matmul_state,
    )
    return output.reshape(*leading, output_channels, output_dim)


@torch.library.register_fake(_coupling_tensor_product_forward)
def _coupling_tensor_product_forward_fake(
    left: Tensor,
    right: Tensor,
    coefficients: Tensor,
    weights: Tensor,
    has_weights: bool,
    connection_mode: str,
    scale: float,
    input_precision: str,
    native_matmul_state: int,
) -> Tensor:
    del scale, input_precision, native_matmul_state
    weights_trailing_ndim = _coupling_weight_trailing_ndim(connection_mode)
    prefixes = (
        (left.shape[:-2], right.shape[:-2])
        if not has_weights
        else (left.shape[:-2], right.shape[:-2], weights.shape[:-weights_trailing_ndim])
    )
    leading = broadcast_shapes(*prefixes, symbolic=True)
    output_channels = _coupling_output_channels(
        connection_mode,
        left.shape[-2],
        right.shape[-2],
        weights.shape[-1] if has_weights else None,
    )
    return left.new_empty((*leading, output_channels, coefficients.shape[-1]))


_COUPLING_TENSOR_PRODUCT_BACKWARD_SCHEMA = (
    "(Tensor upstream, Tensor left, Tensor right, Tensor coefficients, Tensor weights, "
    "bool has_weights, str connection_mode, float scale, str input_precision, int native_matmul_state, "
    "bool need_left, bool need_right, bool need_coefficients, bool need_weights) "
    "-> (Tensor?, Tensor?, Tensor?, Tensor?)"
)


@torch.library.custom_op(
    "oops::_coupling_tensor_product_backward",
    mutates_args=(),
    device_types="cuda",
    schema=_COUPLING_TENSOR_PRODUCT_BACKWARD_SCHEMA,
)
def _coupling_tensor_product_backward(
    upstream: Tensor,
    left: Tensor,
    right: Tensor,
    coefficients: Tensor,
    weights: Tensor,
    has_weights: bool,
    connection_mode: str,
    scale: float,
    input_precision: str,
    native_matmul_state: int,
    need_left: bool,
    need_right: bool,
    need_coefficients: bool,
    need_weights: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    leading = tuple(upstream.shape[:-2])
    batches = prod(leading)
    if batches == 0 or upstream.numel() == 0 or left.numel() == 0 or right.numel() == 0:
        if connection_mode in ("uvw", "uuw") and has_weights:
            coupling_generic._require_coupling_precision(left.dtype, input_precision, native_matmul_state)
        return (
            torch.zeros_like(left) if need_left else None,
            torch.zeros_like(right) if need_right else None,
            torch.zeros_like(coefficients) if need_coefficients else None,
            torch.zeros_like(weights) if (need_weights and has_weights) else None,
        )
    weights_trailing_ndim = _coupling_weight_trailing_ndim(connection_mode)
    packed_left = _pack_coupling_operand(left, 2, leading, batches)
    packed_right = _pack_coupling_operand(right, 2, leading, batches)
    packed_weights = _pack_coupling_operand(weights, weights_trailing_ndim, leading, batches) if has_weights else None
    packed_upstream = resolve_neg_for_layout(upstream) if is_compiling() else upstream
    if len(leading) != 1:
        packed_upstream = packed_upstream.reshape(batches, *upstream.shape[-2:])

    packed_grad_left, packed_grad_right, grad_coefficients, packed_grad_weights = coupling_generic._run_backward(
        packed_upstream,
        packed_left,
        packed_right,
        coefficients,
        packed_weights,
        connection_mode,
        scale,
        input_precision,
        native_matmul_state,
        need_left=need_left,
        need_right=need_right,
        need_coefficients=need_coefficients,
        need_weights=need_weights and has_weights,
    )
    grad_left = _restore_coupling_gradient(packed_grad_left, left, 2, leading)
    grad_right = _restore_coupling_gradient(packed_grad_right, right, 2, leading)
    grad_weights = (
        _restore_coupling_gradient(packed_grad_weights, weights, weights_trailing_ndim, leading)
        if (need_weights and has_weights)
        else None
    )
    return (
        None if grad_left is None else grad_left.contiguous(),
        None if grad_right is None else grad_right.contiguous(),
        None if grad_coefficients is None else grad_coefficients.contiguous(),
        None if grad_weights is None else grad_weights.contiguous(),
    )


@torch.library.register_fake(_coupling_tensor_product_backward)
def _coupling_tensor_product_backward_fake(
    upstream: Tensor,
    left: Tensor,
    right: Tensor,
    coefficients: Tensor,
    weights: Tensor,
    has_weights: bool,
    connection_mode: str,
    scale: float,
    input_precision: str,
    native_matmul_state: int,
    need_left: bool,
    need_right: bool,
    need_coefficients: bool,
    need_weights: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    del upstream, connection_mode, scale, input_precision, native_matmul_state
    return (
        torch.empty_like(left, memory_format=torch.contiguous_format) if need_left else None,
        torch.empty_like(right, memory_format=torch.contiguous_format) if need_right else None,
        torch.empty_like(coefficients, memory_format=torch.contiguous_format) if need_coefficients else None,
        torch.empty_like(weights, memory_format=torch.contiguous_format) if (need_weights and has_weights) else None,
    )


def _coupling_tensor_product_setup_context(ctx, inputs, output) -> None:
    del output
    (
        left,
        right,
        coefficients,
        weights,
        has_weights,
        connection_mode,
        scale,
        input_precision,
        native_matmul_state,
    ) = inputs
    ctx.save_for_backward(left, right, coefficients, weights)
    ctx.has_weights = has_weights
    ctx.connection_mode = connection_mode
    ctx.scale = scale
    ctx.input_precision = input_precision
    ctx.native_matmul_state = native_matmul_state


@torch.autocast("cuda", enabled=False)
def _coupling_native_vjp(
    upstream: Tensor,
    left: Tensor,
    right: Tensor,
    coefficients: Tensor,
    weights: Tensor | None,
    *,
    connection_mode: str,
    scale: float,
    needs: tuple[bool, bool, bool, bool],
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    operands = (left, right, coefficients, weights)
    actual_needs = (needs[0], needs[1], needs[2], needs[3] and weights is not None)
    if not any(actual_needs):
        return None, None, None, None
    with native_autograd():
        leaves = tuple(
            value.detach().requires_grad_() if need and value is not None and not value.requires_grad else value
            for value, need in zip(operands, actual_needs, strict=True)
        )
        views = independent_grad_views(leaves, actual_needs)
        active = tuple(value for value, need in zip(views, actual_needs, strict=True) if need and value is not None)
        output = _coupling_tensor_product_native(
            views[0],  # type: ignore[arg-type]
            views[1],  # type: ignore[arg-type]
            views[2],  # type: ignore[arg-type]
            connection_mode=connection_mode,
            weights=views[3],
            scale=scale,
        )
        if not output.requires_grad:
            return tuple(
                torch.zeros_like(value) if need and value is not None else None
                for value, need in zip(operands, actual_needs, strict=True)
            )  # type: ignore[return-value]
        grads = iter(
            torch.autograd.grad(
                output,
                active,
                upstream,
                create_graph=torch.is_grad_enabled(),
                allow_unused=True,
                materialize_grads=True,
            )
        )
    return tuple(next(grads) if need else None for need in actual_needs)  # type: ignore[return-value]


def _coupling_tensor_product_autograd_backward(ctx, upstream: Tensor):
    left, right, coefficients, weights = ctx.saved_tensors
    needs = tuple(ctx.needs_input_grad[:4])
    if _higher_order_grad_active() or forward_mode_active(upstream):
        if ctx.connection_mode in ("uvw", "uuw") and ctx.has_weights:
            coupling_generic._require_coupling_precision(left.dtype, ctx.input_precision, ctx.native_matmul_state)
        grad_left, grad_right, grad_coefficients, grad_weights = _coupling_native_vjp(
            upstream,
            left,
            right,
            coefficients,
            weights if ctx.has_weights else None,
            connection_mode=ctx.connection_mode,
            scale=ctx.scale,
            needs=needs,  # type: ignore[arg-type]
        )
        return grad_left, grad_right, grad_coefficients, grad_weights, None, None, None, None, None
    grad_left, grad_right, grad_coefficients, grad_weights = _coupling_tensor_product_backward(
        upstream,
        left,
        right,
        coefficients,
        weights,
        ctx.has_weights,
        ctx.connection_mode,
        ctx.scale,
        ctx.input_precision,
        ctx.native_matmul_state,
        *needs,
    )
    return grad_left, grad_right, grad_coefficients, grad_weights, None, None, None, None, None


torch.library.register_autograd(
    _coupling_tensor_product_forward,
    _coupling_tensor_product_autograd_backward,
    setup_context=_coupling_tensor_product_setup_context,
)

_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _operator in ("_coupling_tensor_product_forward", "_coupling_tensor_product_backward"):
    _NEGATIVE_DISPATCH.impl(_operator, torch.library.fallthrough_kernel)


class _EagerCouplingTensorProduct(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        left: Tensor,
        right: Tensor,
        coefficients: Tensor,
        weights: Tensor | None,
        connection_mode: str,
        scale: float,
        input_precision: str,
        native_matmul_state: int,
        leading: tuple[int, ...],
        output_channels: int,
    ) -> Tensor:
        batches = prod(leading)
        has_weights = weights is not None
        weights_trailing_ndim = _coupling_weight_trailing_ndim(connection_mode)
        packed_left = _pack_coupling_operand(left, 2, leading, batches)
        packed_right = _pack_coupling_operand(right, 2, leading, batches)
        packed_weights = (
            _pack_coupling_operand(weights, weights_trailing_ndim, leading, batches) if weights is not None else None
        )
        ctx.save_for_backward(
            left,
            right,
            coefficients,
            weights if has_weights else left.new_empty(0),
            packed_left,
            packed_right,
            *(() if packed_weights is None else (packed_weights,)),
        )
        ctx.has_weights = has_weights
        ctx.connection_mode = connection_mode
        ctx.scale = scale
        ctx.input_precision = input_precision
        ctx.native_matmul_state = native_matmul_state
        ctx.leading = leading
        output = coupling_generic._run_forward(
            packed_left,
            packed_right,
            coefficients,
            packed_weights,
            connection_mode,
            scale,
            input_precision,
            native_matmul_state,
            verify_precision=False,
        )
        return output.reshape(*leading, output_channels, coefficients.shape[-1])

    @staticmethod
    def backward(ctx, upstream: Tensor):
        saved = ctx.saved_tensors
        left, right, coefficients, raw_weights, packed_left, packed_right = saved[:6]
        packed_weights = saved[6] if ctx.has_weights else None
        weights = raw_weights if ctx.has_weights else None
        need_left, need_right, need_coefficients, need_weights = ctx.needs_input_grad[:4]

        if _higher_order_grad_active() or forward_mode_active(upstream):
            if ctx.connection_mode in ("uvw", "uuw") and ctx.has_weights:
                coupling_generic._require_coupling_precision(left.dtype, ctx.input_precision, ctx.native_matmul_state)
            grad_left, grad_right, grad_coefficients, grad_weights = _coupling_native_vjp(
                upstream,
                left,
                right,
                coefficients,
                weights,
                connection_mode=ctx.connection_mode,
                scale=ctx.scale,
                needs=(need_left, need_right, need_coefficients, need_weights),
            )
            return grad_left, grad_right, grad_coefficients, grad_weights, None, None, None, None, None, None

        leading = ctx.leading
        batches = prod(leading)
        packed_upstream = upstream if len(leading) == 1 else upstream.reshape(batches, *upstream.shape[-2:])
        packed_grad_left, packed_grad_right, grad_coefficients, packed_grad_weights = coupling_generic._run_backward(
            packed_upstream,
            packed_left,
            packed_right,
            coefficients,
            packed_weights,
            ctx.connection_mode,
            ctx.scale,
            ctx.input_precision,
            ctx.native_matmul_state,
            need_left=need_left,
            need_right=need_right,
            need_coefficients=need_coefficients,
            need_weights=need_weights and ctx.has_weights,
        )
        grad_left = _restore_coupling_gradient(packed_grad_left, left, 2, leading)
        grad_right = _restore_coupling_gradient(packed_grad_right, right, 2, leading)
        grad_weights = (
            _restore_coupling_gradient(
                packed_grad_weights,
                weights,
                _coupling_weight_trailing_ndim(ctx.connection_mode),
                leading,
            )
            if (need_weights and weights is not None)
            else None
        )
        return (
            grad_left,
            grad_right,
            None if grad_coefficients is None else grad_coefficients.contiguous(),
            grad_weights,
            None,
            None,
            None,
            None,
            None,
            None,
        )
