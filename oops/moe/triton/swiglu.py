# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.feedforward.swiglu.triton import grouped_swiglu_backward, grouped_swiglu_forward_
from oops.matmul.triton import grouped_mm_forward, resolve_grouped_mm_precisions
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

from .adjoint_writer import ExpertGradientWriter
from .generic import _run_combine, _run_dispatch, _run_dispatch_backward, _write_combine_gradients
from .profiles import NATIVE_ROUTED_SWIGLU_WORKSPACE_BYTES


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


def _page_rows(channels: int, hidden: int, dtype: torch.dtype) -> int:
    # Packed input and expert adjoint are reused for dX and the route projection.
    # The hidden buffers hold the activation and the two projection adjoints.
    route_bytes = (2 * channels + 3 * hidden) * dtype.itemsize + 64
    return max(1, NATIVE_ROUTED_SWIGLU_WORKSPACE_BYTES // route_bytes)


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
        precision, state = resolve_grouped_mm_precisions(dtype)
        window = max(1, _page_rows(input.shape[1], gate.shape[1], dtype) // expert_indices.shape[1])
        for start in range(0, input.shape[0], window):
            span = slice(start, start + window)
            indices = expert_indices[span]
            packed, offsets, inverse = _run_dispatch(
                input[span], indices, gate.shape[0], dtype, compact_indices=indices.numel() <= INT32_MAX
            )
            grouped_swiglu_forward_(packed, gate, up, down, offsets, precision, state)
            _run_combine(
                packed, inverse, weights[span], None if shared is None else shared[span], scale, out=output[span]
            )
            del packed, offsets, inverse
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


def _backward_page(
    upstream,
    input,
    indices,
    weights,
    gate,
    up,
    down,
    dtype,
    scale,
    page_rows,
    needs,
    grad_input,
    grad_route,
    weight_gradients,
    writer,
):
    need_input, need_route, need_gate, need_up, need_down = needs
    share_activation = need_route and weights is not None and gate.numel() != 0
    grad_expert = (
        torch.empty((indices.numel(), input.shape[1]), device=input.device, dtype=dtype)
        if weights is not None
        else None
    )
    packed, offsets, inverse = _run_dispatch(
        input,
        indices,
        gate.shape[0],
        dtype,
        compact_indices=indices.numel() <= INT32_MAX,
        upstream=upstream if weights is not None else None,
        weights=weights,
        grad_expert=grad_expert,
        scale=scale,
    )
    if need_route and not share_activation:
        grouped_swiglu_forward_(packed, gate, up, down, offsets, *resolve_grouped_mm_precisions(dtype))
        _write_combine_gradients(upstream, packed, inverse, None, None, grad_route, scale)
    activation_consumer = None
    if share_activation:
        assert grad_route is not None and grad_expert is not None

        def write_route_gradient(start, activation, window_offsets, precision, state):
            # The down projection VJPs have already consumed this slice of grad_expert.
            expert = grad_expert[start : start + activation.shape[0]]
            grouped_mm_forward(activation, down, window_offsets, precision, state, out=expert)
            _write_combine_gradients(upstream, expert, inverse, None, None, grad_route, scale, expert_start=start)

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
        weight_accumulators=weight_gradients,
        owned_page_rows=page_rows,
    )
    if writer is not None:
        writer.ready()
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
        writer = ExpertGradientWriter(input.device, need_input and any(needs[2:]))
        grad_route = writer.route(expert_indices.shape) if need_route else None
        weight_gradients = (None, None, None)
        # Never split a token's slots across routing windows.
        page_rows = _page_rows(input.shape[1], gate.shape[1], dtype)
        window = max(1, page_rows // expert_indices.shape[1])
        for start in range(0, input.shape[0], window):
            span = slice(start, start + window)
            weight_gradients = _backward_page(
                upstream[span],
                input[span],
                expert_indices[span],
                None if weights is None else weights[span],
                gate,
                up,
                down,
                dtype,
                scale,
                page_rows,
                needs,
                None if grad_input is None else grad_input[span],
                None if grad_route is None else grad_route[span],
                weight_gradients,
                writer if start + window >= input.shape[0] else None,
            )

        def convert():
            return tuple(
                _contiguous_gradient(gradient.to(projection.dtype)) if gradient is not None else None
                for gradient, projection in zip(weight_gradients, (gate, up, down), strict=True)
            )

        return grad_input, grad_route, *writer.write(convert)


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
