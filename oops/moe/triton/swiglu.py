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

from oops.feedforward.swiglu.triton import grouped_swiglu_backward, run_swiglu
from oops.matmul.triton import grouped_mm_forward
from oops.runtime import (
    INT32_MAX,
    captured_native_matmul_precision_state,
    compact_shape,
    cuda_device_context,
    needs_grad,
    require_native_matmul_precision_state,
    restore_compact_view,
    triton_matmul_domain,
    unsupported,
)

from .generic import (
    _pack_dispatched_rows,
    _run_combine,
    _run_dispatch,
    _run_dispatch_backward,
    _write_combine_gradients,
)
from .profiles import NATIVE_ROUTED_SWIGLU_WORKSPACE_BYTES
from .route_order import _routing_metadata


def _empty_routed_result(input: Tensor, shared: Tensor | None) -> Tensor:
    if shared is not None:
        return shared.clone(memory_format=torch.contiguous_format)
    return torch.zeros(input.shape, device=input.device, dtype=torch.float32)


def _launch_routed_swiglu(input, expert_indices, weights, gate, up, down, shared, dtype, scale):
    native_state = captured_native_matmul_precision_state(triton_matmul_domain(dtype))
    need_input, need_route, need_gate, need_up, need_down = (
        needs_grad(value) for value in (input, weights, gate, up, down)
    )
    shared_dependency = need_input or need_route or need_gate
    retain = [
        shared_dependency or need_up or need_down,
        shared_dependency or need_down,
        shared_dependency or need_up,
    ]
    return _native_forward(input, expert_indices, weights, gate, up, down, shared, dtype, scale, native_state, retain)[
        0
    ]


def _page_tokens(channels: int, hidden: int, top_k: int, dtype: torch.dtype) -> int:
    # A token's full route order stays within one page. Budget the live feature and index buffers together.
    route_bytes = (4 * channels + 4 * hidden) * dtype.itemsize + 64
    return max(1, NATIVE_ROUTED_SWIGLU_WORKSPACE_BYTES // (top_k * route_bytes))


def _live_routes(input, weights):
    return torch.sym_min(1, input.numel()) * torch.sym_min(1, weights.numel())


def _projection_snapshots(projections, dtype, live, retain):
    return tuple(
        (
            torch.empty(compact_shape(value.shape, live), device=value.device, dtype=dtype)
            if keep and value.dtype != dtype
            else None
        )
        for value, keep in zip(projections, retain, strict=True)
    )


def _contiguous_gradient(gradient: Tensor) -> Tensor:
    # Empty and singleton dimensions still need the strides declared by the fake implementation.
    expected_stride = 1
    for size, stride in zip(reversed(gradient.shape), reversed(gradient.stride()), strict=True):
        if stride != expected_stride:
            return gradient.clone(memory_format=torch.contiguous_format)
        expected_stride *= max(size, 1)
    return gradient


@torch.library.custom_op(
    "oops::_routed_swiglu_native_forward",
    mutates_args=(),
    device_types="cuda",
    schema=(
        "(Tensor input, Tensor expert_indices, Tensor weights, Tensor gate, Tensor up, Tensor down, Tensor? shared, "
        "ScalarType dtype, float scale, int native_state, bool[] retain) "
        "-> (Tensor, Tensor?, Tensor?, Tensor?)"
    ),
)
def _native_forward(
    input: Tensor,
    expert_indices: Tensor,
    weights: Tensor,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    shared: Tensor | None,
    dtype: torch.dtype,
    scale: float,
    native_state: int,
    retain: list[bool],
) -> tuple[Tensor, Tensor | None, Tensor | None, Tensor | None]:
    projections = gate, up, down
    if not _live_routes(input, weights):
        return (
            _empty_routed_result(input, shared),
            *_projection_snapshots(projections, dtype, 0, retain),
        )
    require_native_matmul_precision_state("routed_swiglu", native_state)
    with torch.autocast("cuda", enabled=False):
        gate, up, down = (
            (
                value.to(dtype, memory_format=torch.contiguous_format if retain[0] else torch.preserve_format)
                if value.dtype != dtype
                else value
            )
            for value in projections
        )
        output = torch.empty(input.shape, device=input.device, dtype=torch.float32)
        window = _page_tokens(input.shape[1], gate.shape[1], expert_indices.shape[1], dtype)
        for start in range(0, input.shape[0], window):
            span = slice(start, start + window)
            packed, offsets, inverse = _run_dispatch(input[span], expert_indices[span], gate.shape[0], dtype)
            expert = run_swiglu(packed, gate, up, down, offsets, dtype=dtype)
            del packed
            _run_combine(
                expert, inverse, weights[span], None if shared is None else shared[span], scale, out=output[span]
            )
            del expert, offsets, inverse
    s0, s1, s2 = (
        value if keep and original.dtype != dtype else None
        for original, value, keep in zip(projections, (gate, up, down), retain, strict=True)
    )
    return output, s0, s1, s2


@_native_forward.register_fake
def _native_forward_fake(input, expert_indices, weights, gate, up, down, shared, dtype, scale, native_state, retain):
    live = _live_routes(input, weights)
    return (
        torch.empty(input.shape, device=input.device, dtype=torch.float32),
        *_projection_snapshots((gate, up, down), dtype, live, retain),
    )


def _gradient_metadata(input, route_shape, projections):
    return (
        (input.shape, input.dtype),
        (route_shape, torch.float32),
        *((value.shape, value.dtype) for value in projections),
    )


def _backward_page(upstream, input, indices, weights, gate, up, down, dtype, scale, needs, grad_input, grad_route):
    need_input, need_route, need_gate, need_up, need_down = needs
    _, offsets, inverse = _routing_metadata(indices, gate.shape[0])
    assert offsets is not None
    share_activation = need_route and weights is not None and gate.numel() != 0
    order = (
        torch.empty(
            (inverse.numel(),),
            device=inverse.device,
            dtype=torch.int32 if inverse.numel() <= INT32_MAX else torch.int64,
        )
        if share_activation
        else None
    )
    packed = _pack_dispatched_rows(input, inverse, dtype, route_order=order)
    expert = run_swiglu(packed, gate, up, down, offsets, dtype=dtype) if need_route and not share_activation else None
    grad_expert = torch.empty_like(packed) if weights is not None else None
    _write_combine_gradients(
        upstream, expert, inverse, weights, grad_expert, grad_route if expert is not None else None, scale
    )
    del expert
    activation_consumer = None
    if order is not None:
        assert grad_route is not None

        def write_route_gradient(start, activation, window_offsets, precision, state):
            expert = grouped_mm_forward(activation, down, window_offsets, precision, state)
            _write_combine_gradients(
                upstream,
                expert,
                inverse,
                None,
                None,
                grad_route,
                scale,
                order=order[start : start + activation.shape[0]],
            )

        activation_consumer = write_route_gradient
    if grad_expert is None:
        return None, None, None
    grad_packed, grad_gate, grad_up, grad_down = grouped_swiglu_backward(
        grad_expert,
        packed,
        gate,
        up,
        down,
        offsets,
        (need_input, need_gate, need_up, need_down),
        activation_consumer=activation_consumer,
    )
    if grad_packed is not None:
        assert grad_input is not None
        _run_dispatch_backward(grad_packed, inverse, input.shape[1], input.dtype, out=grad_input)
    return grad_gate, grad_up, grad_down


@torch.library.custom_op(
    "oops::_routed_swiglu_native_backward",
    mutates_args=(),
    device_types="cuda",
    schema=(
        "(Tensor upstream, Tensor input, Tensor expert_indices, Tensor? weights, Tensor gate, Tensor up, Tensor down, "
        "ScalarType dtype, float scale, int native_state, SymInt live, bool[] needs)"
        " -> (Tensor?, Tensor?, Tensor?, Tensor?, Tensor?)"
    ),
)
def _native_backward(
    upstream,
    input,
    expert_indices,
    weights,
    gate,
    up,
    down,
    dtype,
    scale,
    native_state,
    live,
    needs,
):
    if not live:
        return tuple(
            torch.zeros((1,) * len(shape), device=input.device, dtype=kind) if need else None
            for (shape, kind), need in zip(
                _gradient_metadata(input, expert_indices.shape, (gate, up, down)), needs, strict=True
            )
        )
    require_native_matmul_precision_state("routed_swiglu", native_state)
    need_input, need_route, _, _, _ = needs
    with cuda_device_context(input.device), torch.autocast("cuda", enabled=False):
        grad_input = torch.empty(input.shape, device=input.device, dtype=input.dtype) if need_input else None
        grad_route = torch.empty(expert_indices.shape, device=input.device, dtype=torch.float32) if need_route else None
        weight_gradients: list[Tensor | None] = [None, None, None]
        window = _page_tokens(input.shape[1], gate.shape[1], expert_indices.shape[1], dtype)
        for start in range(0, input.shape[0], window):
            span = slice(start, start + window)
            partials = _backward_page(
                upstream[span],
                input[span],
                expert_indices[span],
                None if weights is None else weights[span],
                gate,
                up,
                down,
                dtype,
                scale,
                needs,
                None if grad_input is None else grad_input[span],
                None if grad_route is None else grad_route[span],
            )
            for index, partial in enumerate(partials):
                if partial is not None:
                    accumulated = weight_gradients[index]
                    weight_gradients[index] = partial if accumulated is None else accumulated.add_(partial)
            del partials, partial
    return (
        grad_input,
        grad_route,
        *(
            _contiguous_gradient(gradient.to(projection.dtype)) if gradient is not None else None
            for gradient, projection in zip(weight_gradients, (gate, up, down), strict=True)
        ),
    )


@_native_backward.register_fake
def _native_backward_fake(
    upstream,
    input,
    expert_indices,
    weights,
    gate,
    up,
    down,
    dtype,
    scale,
    native_state,
    live,
    needs,
):
    del upstream, dtype, scale, native_state
    return tuple(
        torch.empty(compact_shape(shape, live), device=input.device, dtype=kind) if need else None
        for (shape, kind), need in zip(
            _gradient_metadata(input, expert_indices.shape, (gate, up, down)), needs, strict=True
        )
    )


def _setup_native_context(ctx, inputs, output):
    input, expert_indices, weights, gate, up, down, _, dtype, scale, native_state, retain = inputs
    _, *snapshots = output
    ctx.mark_non_differentiable(*(value for value in snapshots if value is not None))
    ctx.set_materialize_grads(False)
    if retain[0]:
        projections = gate, up, down
        prepared = tuple(
            (value if snapshot is None else snapshot) if keep else None
            for value, snapshot, keep in zip(projections, snapshots, retain, strict=True)
        )
        need_projections = any(ctx.needs_input_grad[index] for index in (0, 3, 4, 5))
        ctx.save_for_backward(input, expert_indices, weights if need_projections else None, *prepared)
        ctx.options = dtype, scale, native_state, _live_routes(input, weights)
        ctx.gradient_metadata = _gradient_metadata(input, weights.shape, projections)


def _native_autograd_backward(ctx, upstream, *_ignored):
    if upstream is None:
        return (None,) * 11
    if torch.is_grad_enabled():
        raise unsupported("routed_swiglu", "supports first-order reverse mode only")
    needs = [ctx.needs_input_grad[index] for index in (0, 2, 3, 4, 5)]
    grad_shared = upstream if ctx.needs_input_grad[6] else None
    if not any(needs):
        return None, None, None, None, None, None, grad_shared, None, None, None, None

    live = ctx.options[-1]
    input, expert_indices, weights, gate, up, down = ctx.saved_tensors
    # Unread projections require only the prepared shape and dtype for their VJP.
    up = gate if up is None else up
    down = gate.mT if down is None else down
    updates = _native_backward(upstream, input, expert_indices, weights, gate, up, down, *ctx.options, needs)
    restored = []
    for update, (shape, dtype) in zip(updates, ctx.gradient_metadata, strict=True):
        if update is not None:
            update = update.to(dtype)
            if not statically_known_true(live == 1):
                update = restore_compact_view(update, shape, live)
        restored.append(update)
    dx, dr, dg, du, dd = restored
    return dx, None, dr, dg, du, dd, grad_shared, None, None, None, None


_native_forward.register_autograd(_native_autograd_backward, setup_context=_setup_native_context)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in ("_routed_swiglu_native_forward", "_routed_swiglu_native_backward"):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)
