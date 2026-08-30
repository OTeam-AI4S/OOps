# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
from torch import Tensor

from oops.core.math import ceil_div
from oops.runtime import cuda_device_caps, cuda_device_caps_if_needed, cuda_device_context
from oops.runtime.cuda import MAX_FEATURE_TILES, feature_grid, launch_program_tiles

from ..precision import _resolve_categorical_msa_projection_dot_precision
from . import kernel
from .profiles import (
    _resolve_backward_continuous_plan,
    _resolve_backward_weight_plan,
    _resolve_plan,
    _target_changes_plan,
)
from .schedule import CategoricalProjectionPlan, CategoricalProjectionProblem

_WEIGHT_PARTIAL_BYTES = 4 << 20
_WEIGHT_PARTIAL_TABLES = 64


def supports_prepared_categorical_msa_projection(
    tokens: Tensor,
    continuous: Tensor,
    weight: Tensor,
) -> bool:
    return tokens.is_cuda and all(operand.layout == torch.strided for operand in (tokens, continuous, weight))


def prepare_eager_categorical_msa_projection(
    tokens: Tensor,
    continuous: Tensor,
    weight: Tensor,
) -> CategoricalProjectionPlan | None:
    if not supports_prepared_categorical_msa_projection(tokens, continuous, weight):
        return None
    return _projection_plan(tokens.numel(), weight.shape[0], continuous.dtype, tokens.device)


def _prepare_projection_operand(
    value: Tensor,
    dtype: torch.dtype | None = None,
    *,
    memory_format: torch.memory_format = torch.preserve_format,
) -> Tensor:
    dtype = value.dtype if dtype is None else dtype
    if not value.is_neg():
        if dtype == value.dtype and memory_format is torch.contiguous_format:
            return value.contiguous()
        return value.to(dtype=dtype, memory_format=memory_format)
    physical = torch._neg_view(value)
    prepared = torch.empty_like(physical, dtype=dtype, memory_format=memory_format)
    return torch.neg(physical, out=prepared) if dtype == value.dtype else prepared.copy_(value)


def _projection_plan(rows: int, channels: int, dtype: torch.dtype, device: torch.device) -> CategoricalProjectionPlan:
    problem = CategoricalProjectionProblem(rows, channels, dtype)
    target = cuda_device_caps_if_needed(device, _target_changes_plan(problem))
    return _resolve_plan(problem, target=target)


def _run_categorical_msa_projection(
    tokens: Tensor,
    continuous: Tensor,
    weight: Tensor,
    plan: CategoricalProjectionPlan | None = None,
    *,
    prepared_dtype: torch.dtype | None = None,
) -> Tensor:
    with cuda_device_context(tokens.device):
        rows = tokens.numel()
        channels = weight.shape[0]
        dtype = continuous.dtype if prepared_dtype is None else prepared_dtype
        output = torch.empty((*tokens.shape, channels), device=continuous.device, dtype=dtype)
        if rows == 0 or channels == 0:
            return output
        if plan is None:
            plan = _projection_plan(rows, channels, dtype, tokens.device)
        tokens = _prepare_projection_operand(tokens, memory_format=torch.contiguous_format)
        continuous = _prepare_projection_operand(continuous, prepared_dtype, memory_format=torch.contiguous_format)
        weight = _prepare_projection_operand(weight, prepared_dtype)
        weight_layout = None if weight.is_contiguous() else weight.stride()
        vocabulary_size = weight.shape[1] - 2
        arguments = (
            tokens,
            continuous,
            weight,
            output,
            rows,
            vocabulary_size,
            channels,
            plan.block_rows,
            plan.block_channels,
        )
        row_tiles, grid_y, grid_z = plan.grid
        for start in range(0, plan.channel_tiles, MAX_FEATURE_TILES):
            _, page_y, page_z = (
                (row_tiles, grid_y, grid_z)
                if start == 0
                else feature_grid(row_tiles, min(plan.channel_tiles - start, MAX_FEATURE_TILES))
            )
            launch_program_tiles(
                kernel._categorical_msa_projection,
                row_tiles,
                *arguments,
                grid_tail=(page_y, page_z),
                feature_start=start or None,
                weight_layout=weight_layout,
                num_warps=plan.num_warps,
            )
        return output


def _categorical_msa_projection_backward_impl(
    upstream: Tensor,
    tokens: Tensor | None,
    continuous: Tensor | None,
    weight: Tensor | None,
    vocabulary_size: int,
    continuous_grad_dtype: torch.dtype | None,
    weight_grad_dtype: torch.dtype | None,
    native_matmul_state: int,
    *,
    prepared_dtype: torch.dtype | None = None,
) -> tuple[Tensor | None, Tensor | None]:
    device = upstream.device
    with cuda_device_context(device):
        if upstream.numel() == 0:
            return (
                (
                    torch.zeros((1,) * upstream.ndim, device=device, dtype=continuous_grad_dtype)
                    if continuous_grad_dtype is not None
                    else None
                ),
                torch.zeros((1, 1), device=device, dtype=weight_grad_dtype) if weight_grad_dtype is not None else None,
            )
        channels = upstream.shape[-1]
        rows = upstream.numel() // channels
        compute_dtype = upstream.dtype if prepared_dtype is None else prepared_dtype
        flat_upstream = _prepare_projection_operand(upstream, compute_dtype).reshape(rows, channels)
        target = cuda_device_caps(device)
        dot_precision, fp16_acc = _resolve_categorical_msa_projection_dot_precision(
            compute_dtype, native_matmul_state, target
        )
        problem = CategoricalProjectionProblem(rows, channels, compute_dtype)

        grad_continuous = None
        if continuous_grad_dtype is not None:
            assert weight is not None
            continuous_weight = _prepare_projection_operand(weight[:, vocabulary_size:], compute_dtype)
            cont_plan = _resolve_backward_continuous_plan(problem, target=target)
            grad_continuous = torch.empty((*upstream.shape[:-1], 2), device=device, dtype=continuous_grad_dtype)
            launch_program_tiles(
                kernel._categorical_msa_projection_backward_continuous,
                cont_plan.grid[0],
                flat_upstream,
                continuous_weight,
                grad_continuous,
                rows,
                channels,
                flat_upstream.stride(0) or None,
                flat_upstream.stride(1) or None,
                continuous_weight.stride(0),
                continuous_weight.stride(1),
                cont_plan.block_rows,
                cont_plan.block_channels,
                dot_precision=dot_precision,
                fp16_acc=fp16_acc,
                num_warps=cont_plan.num_warps,
            )

        grad_weight = None
        if weight_grad_dtype is not None:
            assert tokens is not None and continuous is not None
            flat_tokens = _prepare_projection_operand(tokens, memory_format=torch.contiguous_format).reshape(rows)
            flat_continuous = _prepare_projection_operand(
                continuous, compute_dtype, memory_format=torch.contiguous_format
            ).reshape(rows, 2)
            weight_plan = _resolve_backward_weight_plan(problem, target=target)
            num_splits, grid_y, grid_z = weight_plan.grid
            # Use separate continuous partials to keep their reduction order fixed even when
            # many CTAs share the categorical bins. Both banks fit the same scratch budget.
            features = vocabulary_size + 2
            capacity = _WEIGHT_PARTIAL_BYTES // (channels * torch.float32.itemsize)
            budget = max(features, min(_WEIGHT_PARTIAL_TABLES * features, capacity))
            # Reserve one eighth for the continuous split sums where capacity permits.
            tables = min(num_splits, max(1, 7 * budget // (8 * features)))
            num_splits = min(num_splits, (budget - tables * vocabulary_size) // 2)
            partials = torch.zeros((tables, vocabulary_size, channels), device=device, dtype=torch.float32)
            cont_partials = torch.empty((num_splits, 2, channels), device=device, dtype=torch.float32)
            for start in range(0, weight_plan.channel_tiles, MAX_FEATURE_TILES):
                _, page_y, page_z = (
                    (num_splits, grid_y, grid_z)
                    if start == 0
                    else feature_grid(num_splits, min(weight_plan.channel_tiles - start, MAX_FEATURE_TILES))
                )
                launch_program_tiles(
                    kernel._categorical_msa_projection_backward_weight,
                    num_splits,
                    flat_upstream,
                    flat_tokens,
                    flat_continuous,
                    partials,
                    cont_partials,
                    rows,
                    vocabulary_size,
                    channels,
                    num_splits,
                    tables,
                    flat_upstream.stride(0) or None,
                    flat_upstream.stride(1) or None,
                    flat_tokens.stride(0),
                    flat_continuous.stride(0),
                    flat_continuous.stride(1),
                    weight_plan.block_rows,
                    weight_plan.block_channels,
                    dot_precision=dot_precision,
                    grid_tail=(page_y, page_z),
                    feature_start=start or None,
                    num_warps=weight_plan.num_warps,
                )
            grad_weight = torch.empty((channels, features), device=device, dtype=compute_dtype)
            launch_program_tiles(
                kernel._merge_weight_partials,
                features * ceil_div(channels, 32),
                partials,
                cont_partials,
                grad_weight,
                vocabulary_size,
                channels,
                tables,
                num_splits,
                32,
                32,
                num_warps=2,
            )
            del partials, cont_partials
            grad_weight = grad_weight.to(weight_grad_dtype)

        return grad_continuous, grad_weight
