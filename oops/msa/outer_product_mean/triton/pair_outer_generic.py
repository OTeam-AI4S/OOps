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

import math

import torch
from torch import Tensor

from oops.core import CoreLaunchContext, CoreTileConfig, TargetDescriptor, select_core_tile
from oops.core._math import _ceil_div
from oops.runtime import (
    STANDARD_FLOAT_DTYPES,
    cuda_device_caps,
    cuda_device_caps_if_needed,
    shared_memory_budget,
    supported_triton_dot_precision,
    tensors_share_device,
    unsupported,
)
from oops.runtime.cuda import INT32_MAX, launch_program_tiles

from . import kernel
from .dispatch import _launch_pair_backward
from .profiles import BACKWARD_PAIR_FALLBACK, BACKWARD_PAIR_TARGETS, TAIL_FALLBACK, TAIL_TARGETS
from .projection_generic import _select_gemm_blocks
from .schedule import (
    PairBackwardPlan,
    PairBackwardProblem,
    PairTailPlan,
    PairTailProblem,
    _make_pair_backward_plan,
    _make_pair_tail_plan,
    _make_pair_weight_backward_plan,
)


def pair_tail_target(device: torch.device) -> TargetDescriptor | None:
    return cuda_device_caps_if_needed(device, bool(TAIL_TARGETS))


def pair_backward_target_for(device: torch.device) -> TargetDescriptor:
    return cuda_device_caps(device)


def _wider_dtype(first: torch.dtype, second: torch.dtype) -> torch.dtype:
    return first if first.itemsize >= second.itemsize else second


def _select_pair_tail_config(
    total_pairs: int,
    channels: int,
    hidden: int,
    tokens: int,
    dtype: torch.dtype,
    *,
    target: TargetDescriptor | None = None,
) -> CoreTileConfig:
    return select_core_tile(
        CoreLaunchContext(
            num_rows=total_pairs,
            channels=channels,
            reduction=hidden,
            tokens=tokens,
            dtype=dtype,
        ),
        TAIL_FALLBACK,
        target=target,
        target_deltas=TAIL_TARGETS,
    )


def _resolve_pair_tail_plan(
    pair_rows: int,
    tokens: int,
    channels: int,
    hidden: int,
    dtype: torch.dtype,
    shared_memory_bytes: int,
    *,
    target: TargetDescriptor | None = None,
) -> PairTailPlan | None:
    return _make_pair_tail_plan(
        PairTailProblem(pair_rows, tokens, channels, hidden, dtype),
        _select_pair_tail_config(
            pair_rows * tokens,
            channels,
            hidden,
            tokens,
            dtype,
            target=target,
        ),
        shared_memory_bytes,
    )


def _select_pair_backward_config(
    total_pairs: int,
    hidden: int,
    dtype: torch.dtype,
    *,
    target: TargetDescriptor | None = None,
) -> CoreTileConfig:
    return select_core_tile(
        CoreLaunchContext(num_rows=total_pairs, channels=hidden, dtype=dtype),
        BACKWARD_PAIR_FALLBACK,
        target=target,
        target_deltas=BACKWARD_PAIR_TARGETS,
    )


def _resolve_pair_backward_plan(
    pair_rows: int,
    tokens: int,
    hidden: int,
    dtype: torch.dtype,
    shared_memory_bytes: int,
    *,
    target: TargetDescriptor | None = None,
) -> PairBackwardPlan | None:
    return _make_pair_backward_plan(
        PairBackwardProblem(pair_rows, tokens, hidden, dtype),
        _select_pair_backward_config(pair_rows * tokens, hidden, dtype, target=target),
        shared_memory_bytes,
    )


def supports_project_pair_outer_mean_launch(
    batch: int,
    chunk_tokens: int,
    tokens: int,
    hidden_side: int,
    channels: int,
    dtype: torch.dtype,
    target: TargetDescriptor | None,
) -> bool:
    return (
        target is not None
        and _resolve_pair_tail_plan(
            batch * chunk_tokens,
            tokens,
            channels,
            hidden_side * hidden_side,
            dtype,
            shared_memory_budget(target),
            target=target,
        )
        is not None
    )


def triton_project_pair_outer_mean_chunk(
    outer: Tensor,
    count: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    out: Tensor,
    *,
    chunk_start: int,
    key_start: int,
    input_precision: str,
    divide_before_projection: bool,
    denominator_eps: float,
    clamp_denominator: bool,
    target: TargetDescriptor | None,
) -> None:
    outer = outer.resolve_neg().contiguous()
    count = count.resolve_neg().contiguous()
    weight = weight.resolve_neg().contiguous()
    bias = None if bias is None else bias.resolve_neg().contiguous()
    batch, chunk_tokens, hidden_left, tokens, hidden_right = outer.shape
    if hidden_left != hidden_right:
        raise ValueError("outer_product_mean pair rows must carry equal hidden axes")
    hidden = hidden_left * hidden_right
    channels = weight.shape[0]
    total_chunk_pairs = batch * chunk_tokens * tokens
    pair_rows = batch * chunk_tokens
    plan = _resolve_pair_tail_plan(
        pair_rows,
        tokens,
        channels,
        hidden,
        _wider_dtype(outer.dtype, weight.dtype),
        shared_memory_budget(outer.device),
        target=target,
    )
    if plan is None:
        raise ValueError("outer_product_mean pair-tail launch grid is unsupported")
    effective_precision = supported_triton_dot_precision(input_precision, cuda_device_caps(outer.device))
    bias_kind = 0 if bias is None else 1
    bias_tensor = weight if bias is None else bias
    kernel._project_outer_mean_forward[plan.grid](
        outer,
        count,
        weight,
        bias_tensor,
        out,
        total_chunk_pairs,
        int(chunk_start),
        int(key_start),
        chunk_tokens,
        tokens,
        out.shape[1],
        hidden,
        hidden_left,
        channels,
        float(denominator_eps),
        bool(divide_before_projection),
        bool(clamp_denominator),
        bias_kind,
        plan.block_rows,
        plan.block_channels,
        plan.block_hidden,
        plan.row_aligned,
        input_precision=effective_precision,
        flat_grid=plan.flat_grid,
        count_stride=int(count.ndim >= 2),
        num_warps=plan.num_warps,
        num_stages=plan.num_stages,
    )


def triton_project_pair_outer_weight_backward(
    outer: Tensor, upstream: Tensor, count: Tensor | None, input_precision: str
) -> Tensor:
    outer = outer.resolve_neg().contiguous()
    upstream = upstream.resolve_neg().contiguous()
    count = None if count is None else count.resolve_neg().contiguous()
    batch, chunk_tokens, hidden, tokens, _ = outer.shape
    channels = upstream.shape[-1]
    problem = PairTailProblem(batch * chunk_tokens, tokens, channels, hidden * hidden, outer.dtype)
    effective_precision = supported_triton_dot_precision(input_precision, cuda_device_caps(outer.device))
    plan = _make_pair_weight_backward_plan(
        problem, upstream.dtype, effective_precision, shared_memory_budget(outer.device)
    )
    if plan is None:
        raise unsupported("outer_product_mean", "output weight gradient exceeds CUDA launch resources")
    shape = (channels, hidden * hidden)
    partials = torch.empty(shape if plan.parts == 1 else (plan.parts, *shape), device=outer.device, dtype=torch.float32)
    launch_program_tiles(
        kernel._project_outer_mean_backward_weight,
        plan.grid[0],
        upstream,
        outer,
        count,
        partials,
        problem.total_pairs,
        tokens,
        chunk_tokens,
        outer.stride(0),
        outer.stride(1),
        hidden,
        channels,
        plan.parts,
        plan.block_channels,
        plan.block_hidden,
        plan.block_pairs,
        effective_precision,
        problem.total_pairs > INT32_MAX - (plan.block_pairs - 1)
        or _ceil_div(problem.total_pairs, plan.block_pairs) * plan.parts > INT32_MAX
        or (outer.dtype == upstream.dtype and outer.dtype in (torch.float16, torch.bfloat16)),
        grid_tail=(plan.parts,),
        count_stride=int(count is None or count.ndim >= 2),
        num_warps=4,
        num_stages=plan.num_stages,
    )
    return partials if plan.parts == 1 else partials.sum(dim=0)


def triton_project_pair_outer_numerator(
    outer: Tensor, weight: Tensor, count: Tensor | None, input_precision: str
) -> Tensor:
    outer = outer.resolve_neg().contiguous()
    weight = weight.resolve_neg().contiguous()
    batch, chunk_tokens, hidden, tokens, _ = outer.shape
    channels = weight.shape[0]
    plan = _resolve_pair_tail_plan(
        batch * chunk_tokens,
        tokens,
        channels,
        hidden * hidden,
        _wider_dtype(outer.dtype, weight.dtype),
        shared_memory_budget(outer.device),
        target=pair_tail_target(outer.device),
    )
    if plan is None:
        raise ValueError("outer_product_mean native numerator launch grid is unsupported")
    effective_precision = supported_triton_dot_precision(input_precision, cuda_device_caps(outer.device))
    dtype = torch.float32 if count is not None else weight.dtype
    out = torch.empty((batch, chunk_tokens, tokens, channels), device=outer.device, dtype=dtype)
    kernel._project_outer_mean_forward[plan.grid](
        outer,
        count.resolve_neg().contiguous() if count is not None else weight,
        weight,
        weight,
        out,
        batch * chunk_tokens * tokens,
        0,
        0,
        chunk_tokens,
        tokens,
        tokens,
        hidden * hidden,
        hidden,
        channels,
        0.0,
        count is not None,
        False,
        0,
        plan.block_rows,
        plan.block_channels,
        plan.block_hidden,
        plan.row_aligned,
        effective_precision,
        flat_grid=plan.flat_grid,
        projection_only=True,
        count_stride=int(count is None or count.ndim >= 2),
        outer_batch_stride=outer.stride(0),
        outer_row_stride=outer.stride(1),
        num_warps=plan.num_warps,
        num_stages=plan.num_stages,
    )
    return out


def triton_project_pair_outer_mean_backward_chunk(
    upstream: Tensor,
    weight: Tensor,
    count: Tensor | None,
    input_precision: str,
    *,
    outer_dtype: torch.dtype,
    target: TargetDescriptor | None,
) -> Tensor:
    upstream = upstream.resolve_neg().contiguous()
    weight = weight.resolve_neg().contiguous()
    count = None if count is None else count.resolve_neg().contiguous()
    batch, chunk_tokens, tokens, channels = upstream.shape
    hidden = weight.shape[1]
    hidden_side = math.isqrt(hidden)
    if hidden_side * hidden_side != hidden:
        raise ValueError("outer_product_mean output-projection input width must be a square")
    total_pairs = batch * chunk_tokens * tokens
    pair_rows = batch * chunk_tokens
    plan = _resolve_pair_backward_plan(
        pair_rows,
        tokens,
        hidden,
        _wider_dtype(upstream.dtype, outer_dtype),
        shared_memory_budget(upstream.device),
        target=target,
    )
    if plan is None:
        raise ValueError("outer_product_mean backward pair launch grid is unsupported")

    effective_precision = supported_triton_dot_precision(input_precision, cuda_device_caps(upstream.device))
    output = torch.empty(
        (batch, chunk_tokens, hidden_side, tokens, hidden_side),
        device=upstream.device,
        dtype=outer_dtype,
    )
    _launch_pair_backward(
        target,
        plan,
        effective_precision,
        upstream,
        weight,
        count,
        output,
        total_pairs,
        chunk_tokens,
        tokens,
        hidden,
        hidden_side,
        channels,
        count_stride=int(count is None or count.ndim >= 2),
    )
    return output


def supports_segmented_outer_product_mean(
    left: Tensor,
    right: Tensor,
    mask: Tensor,
    weight: Tensor,
    bias: Tensor | None,
) -> bool:
    return (
        left.is_cuda
        and tensors_share_device(left, right, mask, weight, bias)
        and left.dim() == 2
        and right.shape == left.shape
        and mask.dim() == 1
        and mask.shape[0] == left.shape[0]
        and weight.dim() == 2
        and weight.shape[1] == left.shape[1] * left.shape[1]
        and (bias is None or bias.shape == (weight.shape[0],))
        and left.dtype in STANDARD_FLOAT_DTYPES
        and right.dtype == left.dtype
        and weight.dtype in STANDARD_FLOAT_DTYPES
        and (bias is None or bias.dtype == weight.dtype)
        and left.is_contiguous()
        and right.is_contiguous()
        and mask.is_contiguous()
        and weight.is_contiguous()
        and (bias is None or bias.is_contiguous())
    )


def _segmented_project_epilogue(
    features: Tensor,
    weight: Tensor,
    count: Tensor,
    bias: Tensor | None,
    output: Tensor,
    *,
    projection_precision: str,
    fp16_acc: bool,
    divide_before_projection: bool,
    denominator_eps: float,
    clamp_denominator: bool,
) -> None:
    rows, hidden_squared = features.shape
    channels = weight.shape[0]
    if rows == 0 or channels == 0:
        return
    features = features.resolve_neg().contiguous()
    weight = weight.resolve_neg().contiguous()
    count = count.resolve_neg().contiguous()
    bias_buf = count if bias is None else bias.resolve_neg().contiguous()
    effective_precision = supported_triton_dot_precision(projection_precision, cuda_device_caps(features.device))
    block_m, block_n, block_k = _select_gemm_blocks(rows, channels, max(hidden_squared, 1))
    programs = _ceil_div(rows, block_m) * _ceil_div(channels, block_n)
    launch_program_tiles(
        kernel._segmented_project_epilogue_forward,
        programs,
        features,
        weight,
        count,
        bias_buf,
        output,
        rows,
        channels,
        hidden_squared,
        float(denominator_eps),
        bool(divide_before_projection),
        bool(clamp_denominator),
        bias is not None,
        block_m,
        block_n,
        block_k,
        input_precision=effective_precision,
        fp16_acc=fp16_acc and weight.dtype is torch.float16,
        num_warps=4,
        num_stages=2,
    )
