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
    needs_grad,
    plain_tensor_call,
    restore_compact_view,
    unsupported,
)

from . import generic
from .generic import _run_combine, _run_dispatch, _run_dispatch_backward


def dispatch(
    input: Tensor, expert_indices: Tensor, num_experts: int, dtype: torch.dtype
) -> tuple[Tensor, Tensor, Tensor]:
    if plain_tensor_call(input, expert_indices):
        if needs_grad(input):
            return _Dispatch.apply(input, expert_indices, num_experts, dtype)
        return _run_dispatch(input, expert_indices, num_experts, dtype)
    return _dispatch(input, expert_indices, num_experts, dtype)


def combine(
    expert_outputs: Tensor,
    inverse: Tensor,
    weights: Tensor,
    shared: Tensor | None,
    scale: float,
) -> Tensor:
    if plain_tensor_call(expert_outputs, inverse, weights, shared):
        if needs_grad(expert_outputs, weights, shared):
            return _Combine.apply(expert_outputs, inverse, weights, shared, scale)
        return _run_combine(expert_outputs, inverse, weights, shared, scale)
    return _combine(expert_outputs, inverse, weights, shared, scale)


@torch.library.custom_op("oops::_moe_dispatch", mutates_args=(), device_types="cuda")
def _dispatch(
    input: Tensor, expert_indices: Tensor, num_experts: int, dtype: torch.dtype
) -> tuple[Tensor, Tensor, Tensor]:
    return _run_dispatch(input, expert_indices, num_experts, dtype)


@torch.library.register_fake(_dispatch)
def _dispatch_fake(
    input: Tensor, expert_indices: Tensor, num_experts: int, dtype: torch.dtype
) -> tuple[Tensor, Tensor, Tensor]:
    tokens, channels = input.shape
    top_k = expert_indices.shape[1]
    return (
        input.new_empty((tokens * top_k, channels), dtype=dtype),
        input.new_empty((num_experts + 1,), dtype=torch.int64),
        input.new_empty((tokens, top_k), dtype=torch.int64),
    )


@torch.library.custom_op("oops::_moe_dispatch_backward", mutates_args=(), device_types="cuda")
def _dispatch_backward(upstream: Tensor, inverse: Tensor, channels: int, dtype: torch.dtype) -> Tensor:
    return _run_dispatch_backward(upstream, inverse, channels, dtype)


@torch.library.register_fake(_dispatch_backward)
def _dispatch_backward_fake(upstream: Tensor, inverse: Tensor, channels: int, dtype: torch.dtype) -> Tensor:
    shape = (inverse.shape[0], channels)
    return upstream.new_empty(compact_shape(shape, _live_dispatch(inverse, channels)), dtype=dtype)


def _live_dispatch(inverse: Tensor, channels: int) -> int:
    return torch.sym_min(inverse.numel(), 1) * torch.sym_min(channels, 1)


def _dispatch_setup_context(ctx, inputs, output) -> None:
    input, _, _, _ = inputs
    _, row_offsets, inverse = output
    ctx.empty_input_shape = input.shape if statically_known_true(_live_dispatch(inverse, input.shape[1]) == 0) else None
    if ctx.empty_input_shape is None:
        ctx.save_for_backward(inverse)
    ctx.channels = input.shape[1]
    ctx.dtype = input.dtype
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(row_offsets, inverse)


def _dispatch_vjp(ctx, upstream, *, eager: bool):
    if upstream is None:
        return None
    if ctx.empty_input_shape is not None:
        return torch.zeros((), device=upstream.device, dtype=ctx.dtype).expand(ctx.empty_input_shape)
    (inverse,) = ctx.saved_tensors
    if eager and not torch.is_grad_enabled() and plain_tensor_call(upstream, inverse):
        gradient = _run_dispatch_backward(upstream, inverse, ctx.channels, ctx.dtype)
    else:
        gradient = _dispatch_backward(upstream, inverse, ctx.channels, ctx.dtype)
    live = _live_dispatch(inverse, ctx.channels)
    if statically_known_true(live == 1):
        return gradient
    return restore_compact_view(gradient, (inverse.shape[0], ctx.channels), live)


def _dispatch_autograd_backward(ctx, upstream, grad_offsets, grad_inverse):
    del grad_offsets, grad_inverse
    return _dispatch_vjp(ctx, upstream, eager=False), None, None, None


torch.library.register_autograd(_dispatch, _dispatch_autograd_backward, setup_context=_dispatch_setup_context)


def _run_combine_backward(
    upstream: Tensor,
    expert_outputs: Tensor | None,
    inverse: Tensor,
    weights: Tensor | None,
    expert_dtype: torch.dtype,
    scale: float,
) -> tuple[Tensor | None, Tensor | None]:
    return generic._run_combine_backward(upstream, expert_outputs, inverse, weights, expert_dtype, scale)


@torch.library.custom_op("oops::_moe_combine", mutates_args=(), device_types="cuda")
def _combine(expert_outputs: Tensor, inverse: Tensor, weights: Tensor, shared: Tensor | None, scale: float) -> Tensor:
    return _run_combine(expert_outputs, inverse, weights, shared, scale)


@torch.library.register_fake(_combine)
def _combine_fake(
    expert_outputs: Tensor, inverse: Tensor, weights: Tensor, shared: Tensor | None, scale: float
) -> Tensor:
    del weights, shared, scale
    return expert_outputs.new_empty((inverse.shape[0], expert_outputs.shape[1]), dtype=torch.float32)


@torch.library.custom_op(
    "oops::_moe_combine_backward",
    mutates_args=(),
    device_types="cuda",
    schema=(
        "(Tensor upstream, Tensor? expert_outputs, Tensor inverse, Tensor? weights, "
        "ScalarType expert_dtype, float scale) -> (Tensor?, Tensor?)"
    ),
)
def _combine_backward(
    upstream: Tensor,
    expert_outputs: Tensor | None,
    inverse: Tensor,
    weights: Tensor | None,
    expert_dtype: torch.dtype,
    scale: float,
) -> tuple[Tensor | None, Tensor | None]:
    return _run_combine_backward(upstream, expert_outputs, inverse, weights, expert_dtype, scale)


@torch.library.register_fake(_combine_backward)
def _combine_backward_fake(
    upstream: Tensor,
    expert_outputs: Tensor | None,
    inverse: Tensor,
    weights: Tensor | None,
    expert_dtype: torch.dtype,
    scale: float,
) -> tuple[Tensor | None, Tensor | None]:
    del scale
    tokens, top_k = inverse.shape
    channels = upstream.shape[1]
    live = torch.sym_min(channels, 1)
    return (
        upstream.new_empty((tokens * top_k, channels), dtype=expert_dtype) if weights is not None else None,
        (
            upstream.new_empty(compact_shape(inverse.shape, live), dtype=torch.float32)
            if expert_outputs is not None
            else None
        ),
    )


def _combine_setup_context(ctx, inputs, output) -> None:
    del output
    expert_outputs, inverse, weights, shared, scale = inputs
    need_expert, need_weights = ctx.needs_input_grad[0], ctx.needs_input_grad[2]
    ctx.empty_routes = (
        (expert_outputs.shape, weights.shape) if statically_known_true(expert_outputs.numel() == 0) else None
    )
    if ctx.empty_routes is None:
        ctx.save_for_backward(
            expert_outputs if need_weights else None,
            inverse if need_expert or need_weights else None,
            weights if need_expert else None,
        )
    ctx.expert_dtype = expert_outputs.dtype
    ctx.scale = scale
    ctx.has_shared = shared is not None


def _combine_autograd_backward(ctx, upstream, *, eager=False):
    grad_shared = upstream if ctx.has_shared and ctx.needs_input_grad[3] else None
    if ctx.empty_routes is not None:
        expert_shape, weight_shape = ctx.empty_routes
        grad_expert = (
            torch.empty(expert_shape, device=upstream.device, dtype=ctx.expert_dtype)
            if ctx.needs_input_grad[0]
            else None
        )
        grad_weights = (
            torch.zeros((), device=upstream.device, dtype=torch.float32).expand(weight_shape)
            if ctx.needs_input_grad[2]
            else None
        )
        return grad_expert, None, grad_weights, grad_shared, None
    expert_outputs, inverse, weights = ctx.saved_tensors
    grad_expert = grad_weights = None
    if inverse is not None:
        operation = (
            _run_combine_backward
            if eager and not torch.is_grad_enabled() and plain_tensor_call(upstream, expert_outputs, inverse, weights)
            else _combine_backward
        )
        grad_expert, grad_weights = operation(upstream, expert_outputs, inverse, weights, ctx.expert_dtype, ctx.scale)
        if grad_weights is not None:
            live = torch.sym_min(upstream.shape[1], 1)
            if not statically_known_true(live == 1):
                grad_weights = restore_compact_view(grad_weights, inverse.shape, live)
    return grad_expert, None, grad_weights, grad_shared, None


torch.library.register_autograd(_combine, _combine_autograd_backward, setup_context=_combine_setup_context)


def _first_order_only(ctx, *upstreams):
    del ctx, upstreams
    raise unsupported("moe routing", "supports first-order reverse mode only")


torch.library.register_autograd(_dispatch_backward, _first_order_only)


torch.library.register_autograd(_combine_backward, _first_order_only)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in ("_moe_dispatch", "_moe_dispatch_backward", "_moe_combine", "_moe_combine_backward"):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)


class _Dispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, expert_indices, num_experts, dtype):
        output = _run_dispatch(input, expert_indices, num_experts, dtype)
        _dispatch_setup_context(ctx, (input, expert_indices, num_experts, dtype), output)
        return output

    @staticmethod
    def backward(ctx, upstream, grad_offsets, grad_inverse):
        del grad_offsets, grad_inverse
        return _dispatch_vjp(ctx, upstream, eager=True), None, None, None


class _Combine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, expert_outputs, inverse, weights, shared, scale):
        output = _run_combine(expert_outputs, inverse, weights, shared, scale)
        _combine_setup_context(ctx, (expert_outputs, inverse, weights, shared, scale), output)
        return output

    @staticmethod
    def backward(ctx, upstream):
        return _combine_autograd_backward(ctx, upstream, eager=True)
