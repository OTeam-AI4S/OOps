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

from ctypes import c_float

import torch
from torch import Tensor

from oops.core._math import _ceil_div
from oops.runtime import cuda_device_context, resolve_neg_preserving_broadcast
from oops.runtime.cuda import launch_program_tiles

from . import kernel
from .profiles import routing_launch
from .route_order import _routing_metadata


def _pack_dispatched_rows(
    input: Tensor, inverse: Tensor, dtype: torch.dtype, *, route_order: Tensor | None = None
) -> Tensor:
    r"""Pack input in the current device context using a stable dispatch inverse."""
    tokens, channels = input.shape
    top_k = inverse.shape[1]
    packed = torch.empty((tokens * top_k, channels), device=input.device, dtype=dtype)
    if packed.numel():
        input = resolve_neg_preserving_broadcast(input)
        inverse = resolve_neg_preserving_broadcast(inverse)
        plan = routing_launch(tokens, channels, top_k, input.device, dtype=dtype)
        launch_program_tiles(
            kernel._dispatch_forward,
            plan.token_programs,
            input,
            inverse,
            packed,
            tokens,
            channels,
            top_k,
            *input.stride(),
            plan.block_rows,
            plan.block_channels,
            UNROLL_SLOTS=plan.block_routes,
            HAS_ROUTE_ORDER=route_order is not None,
            route_order_ptr=route_order,
            num_warps=plan.num_warps,
        )
    return packed


def _write_combine_gradients(
    upstream: Tensor,
    expert_outputs: Tensor | None,
    inverse: Tensor,
    weights: Tensor | None,
    grad_expert: Tensor | None,
    grad_weights: Tensor | None,
    scale: float,
    *,
    order: Tensor | None = None,
) -> None:
    tokens, top_k = inverse.shape
    channels = upstream.shape[1]
    upstream = resolve_neg_preserving_broadcast(upstream)
    expert_outputs = resolve_neg_preserving_broadcast(expert_outputs) if expert_outputs is not None else None
    routed_rows = resolve_neg_preserving_broadcast(inverse) if order is None else order
    weights = resolve_neg_preserving_broadcast(weights) if weights is not None else None
    plan = routing_launch(tokens, channels, top_k, upstream.device, dtype=upstream.dtype)
    launch_program_tiles(
        kernel._combine_backward,
        _ceil_div(routed_rows.numel(), plan.block_rows),
        upstream,
        expert_outputs,
        routed_rows,
        weights,
        grad_expert,
        grad_weights,
        routed_rows.numel(),
        _routing_scale(scale),
        channels,
        top_k,
        *upstream.stride(),
        *(expert_outputs.stride() if expert_outputs is not None else (0, 0)),
        *(routed_rows.stride() if order is None else (0, 0)),
        *(weights.stride() if weights is not None else (0, 0)),
        grad_expert is not None,
        grad_weights is not None,
        plan.block_rows,
        plan.block_channels,
        PACKED_ORDER=order is not None,
        num_warps=plan.num_warps,
    )


def _routing_scale(scale: float) -> float:
    return c_float(scale).value


def _run_dispatch(
    input: Tensor, expert_indices: Tensor, num_experts: int, dtype: torch.dtype
) -> tuple[Tensor, Tensor, Tensor]:
    with cuda_device_context(input.device):
        _, row_offsets, inverse = _routing_metadata(expert_indices, num_experts)
        assert row_offsets is not None
        return _pack_dispatched_rows(input, inverse, dtype), row_offsets, inverse


def _run_dispatch_backward(
    upstream: Tensor,
    inverse: Tensor,
    channels: int,
    dtype: torch.dtype,
    *,
    out: Tensor | None = None,
) -> Tensor:
    tokens, top_k = inverse.shape
    with cuda_device_context(upstream.device):
        if out is None and not (tokens and channels and top_k):
            return upstream.new_zeros((1, 1), dtype=dtype)
        if top_k == 0:
            assert out is not None
            return out.zero_()
        output = torch.empty((tokens, channels), device=upstream.device, dtype=dtype) if out is None else out
        if output.numel():
            upstream = resolve_neg_preserving_broadcast(upstream)
            inverse = resolve_neg_preserving_broadcast(inverse)
            plan = routing_launch(tokens, channels, top_k, upstream.device, dtype=dtype)
            launch_program_tiles(
                kernel._dispatch_backward,
                plan.token_programs,
                upstream,
                inverse,
                output,
                tokens,
                channels,
                top_k,
                *upstream.stride(),
                *inverse.stride(),
                plan.block_rows,
                plan.block_channels,
                UNROLL_SLOTS=plan.block_routes,
                num_warps=plan.num_warps,
            )
        return output


def _run_combine(
    expert_outputs: Tensor,
    inverse: Tensor,
    weights: Tensor,
    shared: Tensor | None,
    scale: float,
    *,
    out: Tensor | None = None,
) -> Tensor:
    tokens, top_k = inverse.shape
    # The caller can combine only the logical columns of a physically padded projection.
    channels = expert_outputs.shape[1] if out is None else out.shape[1]
    with cuda_device_context(expert_outputs.device):
        if top_k == 0:
            if out is not None:
                return out.copy_(resolve_neg_preserving_broadcast(shared)) if shared is not None else out.zero_()
            return (
                resolve_neg_preserving_broadcast(shared).clone(memory_format=torch.contiguous_format)
                if shared is not None
                else torch.zeros((tokens, channels), device=expert_outputs.device, dtype=torch.float32)
            )
        output = (
            torch.empty((tokens, channels), device=expert_outputs.device, dtype=torch.float32) if out is None else out
        )
        if output.numel():
            expert_outputs = resolve_neg_preserving_broadcast(expert_outputs)
            inverse = resolve_neg_preserving_broadcast(inverse)
            weights = resolve_neg_preserving_broadcast(weights)
            shared = resolve_neg_preserving_broadcast(shared) if shared is not None else None
            plan = routing_launch(tokens, channels, top_k, expert_outputs.device, dtype=expert_outputs.dtype)
            launch_program_tiles(
                kernel._combine_forward,
                plan.token_programs,
                expert_outputs,
                inverse,
                weights,
                shared,
                output,
                tokens,
                _routing_scale(scale),
                channels,
                top_k,
                *expert_outputs.stride(),
                *inverse.stride(),
                *weights.stride(),
                *(shared.stride() if shared is not None else (0, 0)),
                shared is not None,
                plan.block_rows,
                plan.block_channels,
                UNROLL_SLOTS=plan.block_routes,
                num_warps=plan.num_warps,
            )
        return output


def _run_combine_backward(
    upstream: Tensor,
    expert_outputs: Tensor | None,
    inverse: Tensor,
    weights: Tensor | None,
    expert_dtype: torch.dtype,
    scale: float,
) -> tuple[Tensor | None, Tensor | None]:
    tokens, top_k = inverse.shape
    channels = upstream.shape[1]
    need_expert = weights is not None
    need_weights = expert_outputs is not None
    with cuda_device_context(upstream.device):
        grad_expert = (
            torch.empty((tokens * top_k, channels), device=upstream.device, dtype=expert_dtype) if need_expert else None
        )
        if channels == 0:
            grad_weights = torch.zeros((1, 1), device=upstream.device, dtype=torch.float32) if need_weights else None
            return grad_expert, grad_weights
        grad_weights = (
            torch.empty((tokens, top_k), device=upstream.device, dtype=torch.float32) if need_weights else None
        )
        if tokens and top_k:
            _write_combine_gradients(upstream, expert_outputs, inverse, weights, grad_expert, grad_weights, scale)
        return grad_expert, grad_weights
