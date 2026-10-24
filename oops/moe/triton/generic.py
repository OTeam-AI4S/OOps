# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from ctypes import c_float

import torch
from torch import Tensor

from oops.core.math import ceil_div
from oops.runtime import cuda_device_context, resolve_neg_preserving_broadcast
from oops.runtime.cuda import launch_program_tiles

from . import kernel
from .profiles import combine_backward_launch, routing_launch
from .route_order import _routing_metadata


def _run_dispatch(
    input: Tensor,
    expert_indices: Tensor,
    num_experts: int,
    dtype: torch.dtype,
    *,
    compact_indices: bool = False,
    upstream: Tensor | None = None,
    weights: Tensor | None = None,
    grad_expert: Tensor | None = None,
    scale: float = 1.0,
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Pack the input and, in routed backward, its corresponding expert adjoints."""
    tokens, channels = input.shape
    top_k = expert_indices.shape[1]
    with cuda_device_context(input.device):
        _, row_offsets, inverse = _routing_metadata(expert_indices, num_experts, compact_indices=compact_indices)
        assert row_offsets is not None
        packed = torch.empty((tokens * top_k, channels), device=input.device, dtype=dtype)
        if not packed.numel():
            return packed, row_offsets, inverse
        input = resolve_neg_preserving_broadcast(input)
        if grad_expert is not None:
            assert upstream is not None and weights is not None
            upstream = resolve_neg_preserving_broadcast(upstream)
            weights = resolve_neg_preserving_broadcast(weights)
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
            upstream,
            weights,
            grad_expert,
            _routing_scale(scale),
            *(upstream.stride() if upstream is not None else (0, 0)),
            *(weights.stride() if weights is not None else (0, 0)),
            UNROLL_SLOTS=plan.block_routes,
            num_warps=plan.num_warps,
        )
        return packed, row_offsets, inverse


def _write_combine_gradients(
    upstream: Tensor,
    expert_outputs: Tensor | None,
    inverse: Tensor,
    weights: Tensor | None,
    grad_expert: Tensor | None,
    grad_weights: Tensor | None,
    scale: float,
    *,
    expert_start: int | None = None,
) -> None:
    tokens, top_k = inverse.shape
    channels = upstream.shape[1]
    upstream = resolve_neg_preserving_broadcast(upstream)
    expert_outputs = resolve_neg_preserving_broadcast(expert_outputs) if expert_outputs is not None else None
    inverse = resolve_neg_preserving_broadcast(inverse)
    weights = resolve_neg_preserving_broadcast(weights) if weights is not None else None
    plan = combine_backward_launch(tokens, channels, top_k, upstream.device, dtype=upstream.dtype)
    launch_program_tiles(
        kernel._combine_backward,
        ceil_div(inverse.numel(), plan.block_rows),
        upstream,
        expert_outputs,
        inverse,
        weights,
        grad_expert,
        grad_weights,
        inverse.numel(),
        _routing_scale(scale),
        channels,
        top_k,
        *upstream.stride(),
        *(expert_outputs.stride() if expert_outputs is not None else (0, 0)),
        *inverse.stride(),
        *(weights.stride() if weights is not None else (0, 0)),
        grad_expert is not None,
        grad_weights is not None,
        plan.block_rows,
        plan.block_channels,
        expert_start=expert_start,
        expert_rows=expert_outputs.shape[0] if expert_start is not None and expert_outputs is not None else None,
        num_warps=plan.num_warps,
    )


def _routing_scale(scale: float) -> float:
    return c_float(scale).value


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
