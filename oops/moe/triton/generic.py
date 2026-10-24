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

from oops.runtime import INT32_MAX, cuda_device_context, resolve_neg_preserving_broadcast
from oops.runtime.cuda import launch_program_tiles

from . import kernel
from .route_order import _ordered_route_slots, _routing_metadata
from .schedule import _routing_launch


def _routing_scale(scale: float) -> float:
    return c_float(scale).value


def _run_dispatch(
    input: Tensor, expert_indices: Tensor, num_experts: int, dtype: torch.dtype
) -> tuple[Tensor, Tensor, Tensor]:
    with cuda_device_context(input.device):
        _, row_offsets, inverse = _routing_metadata(expert_indices, num_experts)
        return _pack_dispatched_rows(input, inverse, dtype), row_offsets, inverse


def _pack_dispatched_rows(input: Tensor, inverse: Tensor, dtype: torch.dtype) -> Tensor:
    """Pack input in the current device context using a stable dispatch inverse."""
    tokens, channels = input.shape
    top_k = inverse.shape[1]
    packed = torch.empty((tokens * top_k, channels), device=input.device, dtype=dtype)
    if packed.numel():
        plan = _routing_launch(tokens, channels, top_k)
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
            plan.block_tokens,
            plan.block_channels,
            negate_input=input.is_neg(),
            unroll_slots=plan.block_routes,
            num_warps=plan.num_warps,
        )
    return packed


def _run_dispatch_backward(
    grad_packed: Tensor,
    inverse: Tensor,
    channels: int,
    dtype: torch.dtype,
    *,
    out: Tensor | None = None,
) -> Tensor:
    tokens, top_k = inverse.shape
    with cuda_device_context(grad_packed.device):
        if out is None and not (tokens and channels and top_k):
            return grad_packed.new_zeros((1, 1), dtype=dtype)
        if top_k == 0:
            assert out is not None
            return out.zero_()
        output = torch.empty((tokens, channels), device=grad_packed.device, dtype=dtype) if out is None else out
        if output.numel():
            inverse = inverse.resolve_neg()
            plan = _routing_launch(tokens, channels, top_k)
            ordered_slots = (
                _ordered_route_slots(inverse, plan.block_routes, compact_slots=True)
                if top_k > plan.block_routes
                else None
            )
            launch_program_tiles(
                kernel._dispatch_backward,
                plan.token_programs,
                grad_packed,
                inverse,
                output,
                tokens,
                channels,
                top_k,
                *grad_packed.stride(),
                *inverse.stride(),
                plan.block_tokens,
                plan.block_channels,
                plan.block_routes,
                narrow_rows=grad_packed.shape[0] <= INT32_MAX,
                negate_gradient=grad_packed.is_neg(),
                ordered_slots=ordered_slots,
                num_warps=plan.num_warps,
                enable_fp_fusion=False,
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
                return out.copy_(shared) if shared is not None else out.zero_()
            return (
                shared.clone(memory_format=torch.contiguous_format)
                if shared is not None
                else torch.zeros((tokens, channels), device=expert_outputs.device, dtype=torch.float32)
            )
        output = (
            torch.empty((tokens, channels), device=expert_outputs.device, dtype=torch.float32) if out is None else out
        )
        if output.numel():
            inverse, weights = inverse.resolve_neg(), resolve_neg_preserving_broadcast(weights)
            plan = _routing_launch(tokens, channels, top_k)
            ordered_slots = (
                _ordered_route_slots(inverse, plan.block_routes, compact_slots=True)
                if top_k > plan.block_routes
                else None
            )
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
                plan.block_tokens,
                plan.block_channels,
                plan.block_routes,
                narrow_order=expert_outputs.shape[0] <= INT32_MAX // plan.block_routes,
                negate_expert=expert_outputs.is_neg(),
                negate_shared=shared is not None and shared.is_neg(),
                ordered_slots=ordered_slots,
                num_warps=plan.num_warps,
                enable_fp_fusion=False,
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
            inverse = inverse.resolve_neg()
            weights = resolve_neg_preserving_broadcast(weights) if weights is not None else None
            plan = _routing_launch(tokens, channels, top_k)
            launch_program_tiles(
                kernel._combine_backward,
                plan.assignment_programs,
                upstream,
                expert_outputs,
                inverse,
                weights,
                grad_expert,
                grad_weights,
                tokens * top_k,
                _routing_scale(scale),
                channels,
                top_k,
                *upstream.stride(),
                *(expert_outputs.stride() if expert_outputs is not None else (0, 0)),
                *inverse.stride(),
                *(weights.stride() if weights is not None else (0, 0)),
                need_expert,
                need_weights,
                plan.block_assignments,
                plan.block_channels,
                negate_expert=expert_outputs is not None and expert_outputs.is_neg(),
                negate_gradient=upstream.is_neg(),
                num_warps=plan.num_warps,
                enable_fp_fusion=False,
            )
        return grad_expert, grad_weights
