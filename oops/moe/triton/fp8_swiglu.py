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

from dataclasses import replace

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.core._math import _ceil_div
from oops.matmul.triton.fp8 import project, weight_gradient
from oops.matmul.triton.fp8_layout import FP8_ROW_ALIGNMENT, FP8Operand, FP8Weight, aligned_fp8_channels
from oops.matmul.triton.fp8_quantize import prepare_weight, quantize_rows
from oops.runtime import (
    INT32_MAX,
    compact_shape,
    cuda_device_caps,
    cuda_device_context,
    restore_compact_gradients,
    unsupported,
)

from .fp8_routing import FP8Route, _pack_routes, _prepare_route
from .fp8_swiglu_backend import (
    _prepare_swiglu_grad_rows,
    _prepare_swiglu_rows,
    _project_down_adjoint,
)
from .generic import _run_combine, _run_combine_backward, _run_dispatch_backward
from .profiles import FP8_ROUTED_SWIGLU_WORKSPACE_BYTES, FP8_WORKSPACE_ROUTES
from .route_order import _routing_metadata

_Gradients = tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None]


def _require_fp8_target(device: torch.device) -> None:
    if cuda_device_caps(device).architecture != "sm90":
        raise unsupported("routed_swiglu", "FP8 requires Hopper")


def _has_routes(input: Tensor, indices: Tensor) -> int:
    return torch.sym_min(input.numel(), 1) * torch.sym_min(indices.numel(), 1)


def _window_tokens(channels: int, hidden: int, top_k: int, experts: int) -> int:
    # Size each token window so its aligned FP8Route always fits int32 TMA and workspace bounds.
    alignment = FP8_ROW_ALIGNMENT
    padded_channels = aligned_fp8_channels(channels)
    padded_hidden = aligned_fp8_channels(hidden)
    row_bytes = torch.sym_max(8 * (padded_channels + padded_hidden), 10 * padded_hidden)
    max_tiles = torch.sym_min(
        INT32_MAX // alignment,
        torch.sym_max(1, FP8_ROUTED_SWIGLU_WORKSPACE_BYTES // (torch.sym_max(row_bytes, 1) * alignment)),
    )
    sparse_routes = torch.sym_max(1, (max_tiles * alignment) // (alignment + 1))
    dense_routes = (max_tiles - torch.sym_min(experts, max_tiles)) * alignment
    max_routes = torch.sym_min(FP8_WORKSPACE_ROUTES, torch.sym_max(sparse_routes, dense_routes))
    return torch.sym_max(max_routes // torch.sym_max(top_k, 1), 1)


def _scale_bank(input: Tensor, expert_indices: Tensor, gate: Tensor) -> Tensor:
    # Empty routes and projections can bypass workspace admission.
    top_k = torch.sym_max(expert_indices.shape[1], 1)
    experts, hidden = gate.shape[0], gate.shape[1]
    routes_per_window = _window_tokens(input.shape[1], hidden, top_k, experts) * top_k
    windows = _ceil_div(expert_indices.numel(), routes_per_window)
    windows *= torch.sym_min(hidden, 1) * torch.sym_min(input.shape[1], 1)
    # One scale vector per weight and one input scalar plus activation vector per window.
    weights = 2 * experts * torch.sym_min(windows, 1)
    return input.new_empty((weights + windows * (experts + 1),), dtype=torch.float32)


def _zero_expert_rows(input: Tensor, expert_indices: Tensor, experts: int, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    with cuda_device_context(input.device):
        _, _, inverse = _routing_metadata(expert_indices, experts, return_offsets=False)
    output = input.new_zeros((), dtype=dtype).expand(expert_indices.numel(), input.shape[1])
    return output, inverse


def _forward_window(
    tokens: Tensor,
    weights: Tensor,
    gate_up_weight: FP8Weight,
    down_weight: FP8Weight,
    shared: Tensor | None,
    dtype: torch.dtype,
    scale: float,
    window_scales: Tensor,
    output: Tensor,
    route: FP8Route,
) -> None:
    top_k = weights.shape[1]
    token_encoding = quantize_rows(tokens, dtype, scale_out=window_scales[-1])
    packed = _pack_routes(tokens, route, top_k=top_k, dtype=dtype, token_encoding=token_encoding)
    del token_encoding
    projections = project(packed, gate_up_weight, route.layout)
    del packed
    activation = _prepare_swiglu_rows(
        projections,
        route.layout,
        rowwise=True,
        columnwise=False,
        scale_out=window_scales[:-1],
    )
    del projections
    expert_output = project(activation, down_weight, route.layout)
    del activation
    _run_combine(expert_output, route.inverse, weights, shared, scale, out=output)


def _forward(
    input: Tensor,
    expert_indices: Tensor,
    weights: Tensor,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    shared: Tensor | None,
    dtype: torch.dtype,
    scale: float,
) -> tuple[Tensor, Tensor]:
    _require_fp8_target(input.device)
    assignments = expert_indices.numel()
    scales = _scale_bank(input, expert_indices, gate)
    if not assignments or not input.numel():
        if shared is not None:
            return shared.clone(memory_format=torch.contiguous_format), scales
        return input.new_zeros(input.shape, dtype=torch.float32), scales
    if not gate.numel():
        expert_output, inverse = _zero_expert_rows(input, expert_indices, gate.shape[0], dtype)
        return _run_combine(expert_output, inverse, weights, shared, scale), scales

    with cuda_device_context(input.device), torch.autocast("cuda", enabled=False):
        experts, hidden = gate.shape[0], gate.shape[1]
        weight_scales = scales[: 2 * experts].view(2, experts)
        window_scales = scales[2 * experts :].view(-1, experts + 1)
        gate_up_weight = prepare_weight(
            gate, up, dtype=dtype, rowwise=True, columnwise=False, scale_out=weight_scales[0]
        )
        down_weight = prepare_weight(
            down, None, dtype=dtype, rowwise=True, columnwise=False, scale_out=weight_scales[1]
        )
        output = input.new_empty(input.shape, dtype=torch.float32)
        top_k = expert_indices.shape[1]
        window = _window_tokens(input.shape[1], hidden, top_k, experts)
        for block, start in enumerate(range(0, input.shape[0], window)):
            span = slice(start, start + window)
            tokens, indices = input[span], expert_indices[span]
            _forward_window(
                tokens,
                weights[span],
                gate_up_weight,
                down_weight,
                shared[span] if shared is not None else None,
                dtype,
                scale,
                window_scales[block],
                output[span],
                _prepare_route(indices, experts),
            )
        return output, scales


def _restore_gradient(grad: Tensor | None, input: Tensor, dtype: torch.dtype) -> Tensor | None:
    if grad is None:
        return None
    return grad[tuple(slice(0, size) for size in input.shape)].to(dtype).to(input.dtype).contiguous()


def _backward_window(
    upstream: Tensor,
    tokens: Tensor,
    routing: Tensor,
    route: FP8Route,
    gate_up_weight: FP8Weight,
    down_weight: FP8Weight | None,
    window_scales: Tensor,
    hidden: int,
    dtype: torch.dtype,
    scale: float,
    *,
    need_gate_up: bool,
    need_down: bool,
    grad_input: Tensor | None,
    grad_route: Tensor | None,
    grad_gate_up: Tensor | None,
    grad_down: Tensor | None,
) -> tuple[Tensor | None, Tensor | None]:
    channels, top_k = tokens.shape[1], routing.shape[1]
    need_route = grad_route is not None
    need_activation_grad = grad_input is not None or need_gate_up
    need_adjoint = need_activation_grad or need_route
    token_encoding: FP8Operand | None = quantize_rows(tokens, dtype, scale=window_scales[-1])
    activation_scale = window_scales[:-1]
    layout = route.layout

    packed = _pack_routes(tokens, route, top_k=top_k, dtype=dtype, token_encoding=token_encoding)
    if not need_gate_up:
        token_encoding = None
    projections = project(packed, gate_up_weight, layout)
    del packed
    activation = (
        _prepare_swiglu_rows(projections, layout, rowwise=False, columnwise=True, scale=activation_scale)
        if need_down or need_route
        else None
    )
    cotangent = _pack_routes(
        upstream,
        route,
        top_k=top_k,
        dtype=dtype,
        gradient_weights=routing,
        route_scale=scale,
        rowwise=need_adjoint,
        columnwise=need_down,
        adjoint=need_adjoint,
    )
    if need_down:
        assert activation is not None
        grad_down = weight_gradient(
            activation,
            cotangent,
            layout,
            out=grad_down,
            logical_shape=(1, channels, hidden),
        )
        if not need_route:
            activation = None
        cotangent = replace(cotangent, columnwise_data=None, columnwise_scale=None)

    activation_grad = None
    if need_adjoint:
        assert down_weight is not None
        activation_grad, _ = _project_down_adjoint(
            cotangent,
            down_weight,
            activation,
            route,
            routing,
            scale,
            need_da=need_activation_grad,
            need_dr=need_route,
            route_out=grad_route,
        )
    del cotangent, activation
    if activation_grad is None:
        return grad_gate_up, grad_down

    projected_grad = _prepare_swiglu_grad_rows(
        projections,
        activation_grad,
        layout,
        rowwise=grad_input is not None,
        columnwise=need_gate_up,
    )
    del projections, activation_grad
    if need_gate_up:
        assert token_encoding is not None
        packed = _pack_routes(
            tokens,
            route,
            top_k=top_k,
            dtype=dtype,
            rowwise=False,
            columnwise=True,
            token_encoding=token_encoding,
        )
        grad_gate_up = weight_gradient(
            packed,
            projected_grad,
            layout,
            out=grad_gate_up,
            logical_shape=(2, hidden, channels),
        )
        del packed
        projected_grad = replace(projected_grad, columnwise_data=None, columnwise_scale=None)
    if grad_input is not None:
        packed_grad = project(projected_grad, gate_up_weight, layout, transpose_weight=True)
        _run_dispatch_backward(packed_grad, route.inverse, channels, tokens.dtype, out=grad_input)
        del packed_grad
    return grad_gate_up, grad_down


def _backward(
    upstream: Tensor,
    input: Tensor,
    expert_indices: Tensor,
    weights: Tensor,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    scales: Tensor,
    dtype: torch.dtype,
    scale: float,
    needs: list[bool],
) -> _Gradients:
    if not _has_routes(input, expert_indices):
        dx, dr, dg, du, dd = (
            value.new_zeros((1,) * value.ndim) if need else None
            for value, need in zip((input, weights, gate, up, down), needs, strict=True)
        )
        return dx, dr, dg, du, dd
    if not gate.numel():
        grad_input, grad_gate, grad_up, grad_down = (
            torch.zeros_like(value, memory_format=torch.contiguous_format) if need else None
            for value, need in zip((input, gate, up, down), (needs[0], *needs[2:]), strict=True)
        )
        grad_weights = None
        if needs[1]:
            expert_output, inverse = _zero_expert_rows(input, expert_indices, gate.shape[0], dtype)
            _, grad_weights = _run_combine_backward(upstream, expert_output, inverse, None, dtype, scale)
        return grad_input, grad_weights, grad_gate, grad_up, grad_down

    need_input, need_route, need_gate, need_up, need_down = needs
    need_gate_up = need_gate or need_up
    need_activation_grad = need_input or need_gate_up
    need_adjoint = need_activation_grad or need_route
    with cuda_device_context(input.device), torch.autocast("cuda", enabled=False):
        experts, hidden, channels = gate.shape
        weight_scales = scales[: 2 * experts].view(2, experts)
        window_scales = scales[2 * experts :].view(-1, experts + 1)
        gate_up_weight = prepare_weight(
            gate, up, dtype=dtype, rowwise=True, columnwise=need_input, scale=weight_scales[0]
        )
        down_weight = (
            prepare_weight(down, None, dtype=dtype, rowwise=False, columnwise=True, scale=weight_scales[1])
            if need_adjoint
            else None
        )
        grad_input = input.new_empty(input.shape) if need_input else None
        grad_route = weights.new_empty(weights.shape) if need_route else None
        grad_gate_up = grad_down = None
        top_k = expert_indices.shape[1]
        window = _window_tokens(channels, hidden, top_k, experts)
        for block, start in enumerate(range(0, input.shape[0], window)):
            span = slice(start, start + window)
            tokens = input[span]
            grad_gate_up, grad_down = _backward_window(
                upstream[span],
                tokens,
                weights[span],
                _prepare_route(expert_indices[span], experts),
                gate_up_weight,
                down_weight,
                window_scales[block],
                hidden,
                dtype,
                scale,
                need_gate_up=need_gate_up,
                need_down=need_down,
                grad_input=grad_input[span] if grad_input is not None else None,
                grad_route=grad_route[span] if grad_route is not None else None,
                grad_gate_up=grad_gate_up,
                grad_down=grad_down,
            )

        grad_gate = grad_gate_up[:, :hidden] if need_gate and grad_gate_up is not None else None
        grad_up = grad_gate_up[:, hidden:] if need_up and grad_gate_up is not None else None
        return (
            grad_input,
            grad_route,
            _restore_gradient(grad_gate, gate, dtype),
            _restore_gradient(grad_up, up, dtype),
            _restore_gradient(grad_down, down, dtype),
        )


_routed_swiglu_fp8 = torch.library.custom_op("oops::_routed_swiglu_fp8", _forward, mutates_args=(), device_types="cuda")
_routed_swiglu_fp8_backward = torch.library.custom_op(
    "oops::_routed_swiglu_fp8_backward",
    _backward,
    mutates_args=(),
    device_types="cuda",
    schema="(Tensor upstream, Tensor input, Tensor expert_indices, Tensor weights, Tensor gate, Tensor up, "
    "Tensor down, Tensor scales, ScalarType dtype, float scale, bool[] needs) "
    "-> (Tensor?, Tensor?, Tensor?, Tensor?, Tensor?)",
)


def _launch_routed_swiglu_fp8(
    input: Tensor,
    expert_indices: Tensor,
    weights: Tensor,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    shared: Tensor | None,
    dtype: torch.dtype,
    scale: float,
) -> Tensor:
    return _routed_swiglu_fp8(input, expert_indices, weights, gate, up, down, shared, dtype, scale)[0]


@_routed_swiglu_fp8.register_fake
def _forward_fake(input, expert_indices, weights, gate, up, down, shared, dtype, scale):
    del weights, up, down, shared, dtype, scale
    return input.new_empty(input.shape, dtype=torch.float32), _scale_bank(input, expert_indices, gate)


@_routed_swiglu_fp8_backward.register_fake
def _backward_fake(upstream, input, expert_indices, weights, gate, up, down, scales, dtype, scale, needs):
    del upstream, scales, dtype, scale
    live = _has_routes(input, expert_indices)
    return tuple(
        value.new_empty(compact_shape(value.shape, live)) if need else None
        for value, need in zip((input, weights, gate, up, down), needs, strict=True)
    )


def _setup_context(ctx, inputs, output):
    ctx.mark_non_differentiable(output[1])
    ctx.set_materialize_grads(False)
    ctx.expert_needs = [ctx.needs_input_grad[index] for index in (0, 2, 3, 4, 5)]
    ctx.empty_operands = None
    if any(ctx.expert_needs):
        input, indices, weights, gate, up, down = inputs[:6]
        if statically_known_true(_has_routes(input, indices) == 0):
            ctx.empty_operands = tuple((value.shape, value.dtype) for value in (input, weights, gate, up, down))
        else:
            need_input, need_route, need_gate, need_up, need_down = ctx.expert_needs
            need_activation = need_input or need_gate or need_up
            ctx.down_metadata = down.shape, down.dtype
            ctx.save_for_backward(
                input,
                indices,
                weights if need_activation or need_down else None,
                gate,
                up,
                down if need_activation or need_route else None,
                output[1],
            )
            ctx.options = inputs[7:]


def _autograd_backward(ctx, upstream, _grad_scales):
    if torch.is_grad_enabled():
        raise unsupported("routed_swiglu", "supports first-order reverse mode only")
    if upstream is None:
        return (None,) * 9
    grad_shared = upstream if ctx.needs_input_grad[6] else None
    if not any(ctx.expert_needs):
        return None, None, None, None, None, None, grad_shared, None, None
    if ctx.empty_operands is not None:
        dx, dr, dg, du, dd = (
            torch.zeros((), dtype=dtype, device=upstream.device).expand(shape) if need else None
            for (shape, dtype), need in zip(ctx.empty_operands, ctx.expert_needs, strict=True)
        )
        return dx, None, dr, dg, du, dd, grad_shared, None, None
    input, indices, weights, gate, up, down, scales = ctx.saved_tensors
    if weights is None:
        weights = torch.empty_strided(indices.shape, (0, 0), device=indices.device, dtype=torch.float32)
    if down is None:
        shape, dtype = ctx.down_metadata
        down = torch.empty_strided(shape, (0, 0, 0), device=input.device, dtype=dtype)
    updates = _routed_swiglu_fp8_backward(
        upstream, input, indices, weights, gate, up, down, scales, *ctx.options, ctx.expert_needs
    )
    live = _has_routes(input, indices)
    dx, dr, dg, du, dd = restore_compact_gradients(updates, (input, weights, gate, up, down), live)
    return dx, None, dr, dg, du, dd, grad_shared, None, None


_routed_swiglu_fp8.register_autograd(_autograd_backward, setup_context=_setup_context)
