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

from collections.abc import Sequence
from math import prod

import torch
import triton.language as tl
from torch import Tensor

from oops.core._math import _ceil_div, _next_power_of_two
from oops.runtime import (
    MIN_DOT_BLOCK,
    cuda_device_caps,
    cuda_device_context,
    cuda_wide_matmul_requires_fp32,
    empty_contiguous,
    functorch_transforms_active,
    is_tracing,
    matmul_precision,
    shared_memory_budget,
)
from oops.runtime.cuda import feature_grid, launch_program_tiles

from . import kernel
from .problem_generic import (
    _collapse_leading_layout,
    _collapse_row_layout,
    _is_2d_strided,
    _pair_weight_layout_code,
    _resolve_plan,
)
from .profiles import SCHEDULES
from .schedule import (
    FactorizedLinearProblem,
    SegmentedFactorizedLinearPhase,
    SegmentedFactorizedLinearProblem,
)

_TRITON_DTYPES = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
}


def _row_layout_args(
    tensor: Tensor | None,
) -> tuple[tuple[int, int, int, int, int, int], tuple[int, tuple[int, ...], tuple[int, ...], bool]]:
    if tensor is None:
        return (1, 1, 0, 0, 0, 1), (0, (), (), True)
    rank_mode, d1, d2, s0, s1, s2, extra_shape, extra_strides, col_stride, col_contiguous = _collapse_row_layout(tensor)
    return (d1, d2, s0, s1, s2, col_stride), (rank_mode, extra_shape, extra_strides, col_contiguous)


def factorized_linear_token_reduce(
    upstream: Tensor,
    compute_dtype: torch.dtype | None = None,
    *,
    need_bias_fp32: bool = False,
) -> tuple[Tensor, Tensor, Tensor | None]:
    with cuda_device_context(upstream.device):
        target_dtype = upstream.dtype if compute_dtype is None else compute_dtype
        batch_dims = upstream.shape[:-3]
        rows_i = int(upstream.shape[-3])
        rows_j = int(upstream.shape[-2])
        channels = int(upstream.shape[-1])
        batch_size = prod(batch_dims)
        left_shape = (*batch_dims, rows_i, channels)
        right_shape = (*batch_dims, rows_j, channels)
        if batch_size == 0 or rows_i == 0 or rows_j == 0 or channels == 0:
            grad_left = torch.zeros(left_shape, device=upstream.device, dtype=target_dtype)
            grad_right = torch.zeros(right_shape, device=upstream.device, dtype=target_dtype)
            grad_left_fp32 = (
                torch.zeros(left_shape, device=upstream.device, dtype=torch.float32) if need_bias_fp32 else None
            )
            return grad_left, grad_right, grad_left_fp32

        grad_left = empty_contiguous(left_shape, device=upstream.device, dtype=target_dtype)
        grad_right = empty_contiguous(right_shape, device=upstream.device, dtype=target_dtype)
        grad_left_fp32 = (
            empty_contiguous(left_shape, device=upstream.device, dtype=torch.float32) if need_bias_fp32 else None
        )
        max_tokens = max(rows_i, rows_j)
        target = cuda_device_caps(upstream.device)
        problem = FactorizedLinearProblem(batch_size, max_tokens, 0, 0, channels, target_dtype, "ieee")
        config = SCHEDULES.token_reduction.select(problem, target)
        block_channels = min(config.block_channels, max(MIN_DOT_BLOCK, _next_power_of_two(channels)))
        block_reduction = min(config.block_reduction, max(MIN_DOT_BLOCK, _next_power_of_two(max_tokens)))

        if upstream.is_contiguous():
            strides = (1, 1, rows_i * rows_j * channels, 0, 0, rows_j * channels, channels, 1)
            layout_spec: tuple[int, tuple[int, ...], tuple[int, ...], bool] = (
                0 if batch_size == 1 else 1,
                (),
                (),
                True,
            )
        else:
            rank_mode, d1, d2, s0, s1, s2, extra_shape, extra_strides = _collapse_leading_layout(
                batch_dims, upstream.stride()[:-3]
            )
            stride_i, stride_j, stride_c = int(upstream.stride(-3)), int(upstream.stride(-2)), int(upstream.stride(-1))
            strides = (d1, d2, s0, s1, s2, stride_i, stride_j, stride_c)
            layout_spec = (rank_mode, extra_shape, extra_strides, stride_c == 1)

        grid = feature_grid(batch_size * max_tokens, _ceil_div(channels, block_channels))
        dims = (batch_size, rows_i, rows_j, max_tokens, channels)
        launch_program_tiles(
            kernel._factorized_grad_token_reduce,
            grid[0],
            upstream,
            grad_left,
            grad_right,
            grad_left if grad_left_fp32 is None else grad_left_fp32,
            *dims,
            *strides,
            *layout_spec,
            rows_i == rows_j,
            upstream.is_neg(),
            _TRITON_DTYPES[target_dtype],
            need_bias_fp32,
            block_channels,
            block_reduction,
            num_warps=config.num_warps,
            num_stages=config.num_stages,
            grid_tail=grid[1:],
        )
        return grad_left, grad_right, grad_left_fp32


def segmented_factorized_linear_token_reduce(
    upstream: Tensor,
    token_offsets: Tensor,
    pair_offsets: Tensor,
    problem: SegmentedFactorizedLinearProblem,
    compute_dtype: torch.dtype | None = None,
    *,
    need_bias_fp32: bool = False,
) -> tuple[Tensor, Tensor, Tensor | None]:
    with cuda_device_context(upstream.device):
        target_dtype = problem.dtype if compute_dtype is None else compute_dtype
        token_offsets = token_offsets.resolve_neg().contiguous()
        pair_offsets = pair_offsets.resolve_neg().contiguous()
        shape = (problem.total_token_rows, problem.output_channels)
        if upstream.numel() == 0 or problem.total_token_rows == 0:
            grad_left = torch.zeros(shape, device=upstream.device, dtype=target_dtype)
            grad_right = torch.zeros(shape, device=upstream.device, dtype=target_dtype)
            grad_left_fp32 = torch.zeros(shape, device=upstream.device, dtype=torch.float32) if need_bias_fp32 else None
            return grad_left, grad_right, grad_left_fp32

        packed = upstream.is_contiguous()
        plan = _resolve_plan(problem, SegmentedFactorizedLinearPhase.TOKEN_REDUCTION, upstream.device)
        grad_left = torch.empty(shape, device=upstream.device, dtype=target_dtype)
        grad_right = torch.empty_like(grad_left)
        grad_left_fp32 = torch.empty(shape, device=upstream.device, dtype=torch.float32) if need_bias_fp32 else None
        kernel._segmented_factorized_linear_token_reduce[plan.grid](
            upstream,
            token_offsets,
            pair_offsets,
            grad_left,
            grad_right,
            grad_left if grad_left_fp32 is None else grad_left_fp32,
            problem.num_samples,
            problem.groups * problem.output_channels,
            plan.grid[0],
            plan.block_rows,
            plan.block_channels,
            plan.block_reduction,
            upstream.is_neg(),
            _TRITON_DTYPES[target_dtype],
            need_bias_fp32,
            upstream_cell_stride=None if packed else upstream.stride(0),
            upstream_feature_shape=() if packed else tuple(upstream.shape[1:]),
            upstream_feature_strides=() if packed else upstream.stride()[1:],
            num_warps=plan.num_warps,
            num_stages=plan.num_stages,
        )
        return grad_left, grad_right, grad_left_fp32


def factorized_linear_grad_pair(
    upstream: Tensor,
    weight: Tensor,
    pair_shape: Sequence[int],
    token_size: int,
    pair_prefix_size: int,
    compute_dtype: torch.dtype,
    out_dtype: torch.dtype,
    *,
    input_precision: str,
    fp16_accumulation: bool,
) -> Tensor:
    with cuda_device_context(upstream.device):
        pair_size = int(pair_shape[-1])
        grad_pair = empty_contiguous(pair_shape, device=upstream.device, dtype=out_dtype)
        if grad_pair.numel() == 0:
            return grad_pair
        channels = int(upstream.shape[-1])
        num_rows = upstream.numel() // channels
        target = cuda_device_caps(upstream.device)
        budget = shared_memory_budget(target)
        plan = SCHEDULES.resolve_backward_gemm(
            num_rows,
            pair_size,
            channels,
            compute_dtype,
            input_precision,
            budget,
            weight_operands=1,
            target=target,
        )
        up_strides, up_spec = _row_layout_args(upstream)
        dims = (num_rows, channels, pair_size, token_size, pair_prefix_size)
        tile = (plan.block_rows, plan.block_channels, plan.block_reduction, plan.input_precision, fp16_accumulation)
        launch_program_tiles(
            kernel._factorized_grad_pair,
            plan.grid[0],
            upstream,
            weight,
            grad_pair.reshape(num_rows, pair_size),
            *dims,
            *up_strides,
            *weight.stride(),
            *up_spec,
            upstream.is_neg(),
            weight.is_neg(),
            _pair_weight_layout_code(pair_prefix_size, pair_size),
            _TRITON_DTYPES[compute_dtype],
            *tile,
            num_warps=plan.num_warps,
            num_stages=plan.num_stages,
            grid_tail=plan.grid[1:],
        )
        return grad_pair


def factorized_linear_grad_token(
    grad_left: Tensor,
    grad_right: Tensor,
    weight: Tensor,
    token_shape: Sequence[int],
    pair_prefix_size: int,
    compute_dtype: torch.dtype,
    out_dtype: torch.dtype,
    *,
    input_precision: str,
    fp16_accumulation: bool,
    reverse_tokens: bool = False,
) -> Tensor:
    with cuda_device_context(grad_left.device):
        token_size = int(token_shape[-1])
        grad_token = empty_contiguous(token_shape, device=grad_left.device, dtype=out_dtype)
        if grad_token.numel() == 0:
            return grad_token
        channels = int(grad_left.shape[-1])
        num_rows = grad_left.numel() // channels
        target = cuda_device_caps(grad_left.device)
        budget = shared_memory_budget(target)
        plan = SCHEDULES.resolve_backward_gemm(
            num_rows,
            token_size,
            channels,
            compute_dtype,
            input_precision,
            budget,
            weight_operands=2,
            target=target,
        )
        dims = (num_rows, channels, token_size, pair_prefix_size)
        tile = (plan.block_rows, plan.block_channels, plan.block_reduction, plan.input_precision, fp16_accumulation)
        launch_program_tiles(
            kernel._factorized_grad_token,
            plan.grid[0],
            grad_left.reshape(num_rows, channels),
            grad_right.reshape(num_rows, channels),
            weight,
            grad_token.reshape(num_rows, token_size),
            *dims,
            *weight.stride(),
            weight.is_neg(),
            reverse_tokens,
            _TRITON_DTYPES[compute_dtype],
            *tile,
            num_warps=plan.num_warps,
            num_stages=plan.num_stages,
            grid_tail=plan.grid[1:],
        )
        return grad_token


def factorized_linear_grad_weight(
    upstream: Tensor,
    pair_features: Tensor,
    token_features: Tensor,
    grad_left: Tensor,
    grad_right: Tensor,
    pair_prefix_size: int,
    compute_dtype: torch.dtype,
    out_dtype: torch.dtype,
    *,
    input_precision: str,
    fp16_accumulation: bool,
    reverse_tokens: bool = False,
) -> Tensor:
    with cuda_device_context(upstream.device):
        channels = int(upstream.shape[-1])
        pair_size = int(pair_features.shape[-1])
        token_size = int(token_features.shape[-1])
        packed_width = pair_size + 2 * token_size
        grad_weight = empty_contiguous((channels, packed_width), device=upstream.device, dtype=out_dtype)
        if grad_weight.numel() == 0:
            return grad_weight
        pair_rows = upstream.numel() // channels
        token_rows = grad_left.numel() // channels
        if pair_rows == 0 and token_rows == 0:
            grad_weight.zero_()
            return grad_weight

        target = cuda_device_caps(upstream.device)
        budget = shared_memory_budget(target)
        plan = SCHEDULES.resolve_weight_backward(
            pair_rows,
            token_rows,
            channels,
            pair_size,
            token_size,
            compute_dtype,
            input_precision,
            budget,
            target=target,
        )
        pair_col_blocks = _ceil_div(pair_size, plan.block_inputs) if pair_size > 0 else 0
        token_col_blocks = _ceil_div(token_size, plan.block_inputs) if token_size > 0 else 0
        partials = torch.empty(
            (plan.num_splits, channels, packed_width),
            device=upstream.device,
            dtype=torch.float32,
        )
        up_strides, up_spec = _row_layout_args(upstream)
        pair_strides, pair_spec = _row_layout_args(pair_features if pair_size > 0 else None)
        tok_strides, tok_spec = _row_layout_args(token_features if token_size > 0 else None)
        dims = (pair_rows, token_rows, channels, pair_size, token_size, pair_prefix_size)
        splits = (pair_col_blocks, token_col_blocks, plan.num_splits, plan.num_token_splits)
        tile = (plan.block_channels, plan.block_inputs, plan.block_reduction, plan.input_precision, fp16_accumulation)

        launch_program_tiles(
            kernel._factorized_weight_backward_partials,
            plan.grid[0],
            upstream,
            pair_features if pair_size > 0 else upstream,
            token_features if token_size > 0 else upstream,
            grad_left.reshape(token_rows, channels),
            grad_right.reshape(token_rows, channels),
            partials,
            *dims,
            *splits,
            *up_strides,
            *pair_strides,
            *tok_strides,
            *up_spec,
            *pair_spec,
            *tok_spec,
            upstream.is_neg(),
            pair_features.is_neg() if pair_size > 0 else False,
            token_features.is_neg() if token_size > 0 else False,
            _pair_weight_layout_code(pair_prefix_size, pair_size),
            reverse_tokens,
            pair_size > 0,
            token_size > 0,
            _TRITON_DTYPES[compute_dtype],
            *tile,
            num_warps=plan.num_warps,
            num_stages=plan.num_stages,
            grid_tail=plan.grid[1:],
        )
        _reduce_partials(
            partials,
            grad_weight,
            compute_dtype=compute_dtype,
            fp16_accumulation=fp16_accumulation,
            num_token_splits=plan.num_token_splits,
            packed_width=packed_width,
            pair_prefix_size=pair_prefix_size,
            token_size=token_size,
            target=target,
        )
        return grad_weight


def factorized_linear_grad_bias(
    source: Tensor,
    compute_dtype: torch.dtype,
    bias_dtype: torch.dtype,
    *,
    source_is_fp32_partial: bool = False,
) -> Tensor:
    with cuda_device_context(source.device):
        channels = int(source.shape[-1])
        grad_bias = empty_contiguous((channels,), device=source.device, dtype=bias_dtype)
        if channels == 0:
            return grad_bias
        num_rows = source.numel() // channels
        if num_rows == 0:
            grad_bias.zero_()
            return grad_bias

        target = cuda_device_caps(source.device)
        problem = FactorizedLinearProblem(max(1, num_rows), 1, 0, 0, channels, compute_dtype, "ieee")
        config = SCHEDULES.bias_reduction.select(problem, target)
        block_channels = min(config.block_channels, max(MIN_DOT_BLOCK, _next_power_of_two(channels)))
        num_splits = min(config.max_splits, max(1, _ceil_div(num_rows, config.block_rows)))
        partials = torch.empty((num_splits, channels), device=source.device, dtype=torch.float32)

        strides, spec = _row_layout_args(source)
        load_compute_type = tl.float32 if source_is_fp32_partial else _TRITON_DTYPES[compute_dtype]
        grid = feature_grid(num_splits, _ceil_div(channels, block_channels))
        launch_program_tiles(
            kernel._column_sum_partials,
            grid[0],
            source,
            partials,
            num_rows,
            channels,
            num_splits,
            *strides,
            *spec,
            source.is_neg(),
            load_compute_type,
            config.block_rows,
            block_channels,
            num_warps=config.num_warps,
            num_stages=config.num_stages,
            grid_tail=grid[1:],
        )
        _reduce_partials(
            partials,
            grad_bias,
            compute_dtype=compute_dtype,
            fp16_accumulation=False,
            target=target,
        )
        return grad_bias


def _reduce_partials(
    partials: Tensor,
    output: Tensor,
    *,
    compute_dtype: torch.dtype,
    fp16_accumulation: bool,
    num_token_splits: int | None = None,
    packed_width: int = 1,
    pair_prefix_size: int = 0,
    token_size: int = 0,
    target,
) -> None:
    num_splits = int(partials.shape[0])
    total_elements = output.numel()
    problem = FactorizedLinearProblem(1, 1, 0, 0, max(1, total_elements), compute_dtype, "ieee")
    config = SCHEDULES.partial_reduction.select(problem, target)
    block_splits = min(config.block_splits, max(1, _next_power_of_two(num_splits)))
    block_columns = config.block_columns * max(1, config.block_splits // block_splits)
    separate_token_splits = num_token_splits is not None and num_token_splits != num_splits
    launch_program_tiles(
        kernel._partial_sum_reduce,
        _ceil_div(total_elements, block_columns),
        partials.reshape(num_splits, total_elements),
        output.reshape(total_elements),
        num_splits,
        num_splits if num_token_splits is None else num_token_splits,
        total_elements,
        packed_width,
        pair_prefix_size,
        token_size,
        separate_token_splits,
        _TRITON_DTYPES[compute_dtype],
        fp16_accumulation,
        block_columns,
        block_splits,
        num_warps=config.num_warps,
        num_stages=config.num_stages,
    )


def _run_factorized_linear_fp32_mm(left: Tensor, right: Tensor) -> Tensor:
    with cuda_device_context(left.device):
        num_rows, reduction_size = int(left.shape[0]), int(left.shape[1])
        num_cols = int(right.shape[1])
        if num_rows == 0 or num_cols == 0 or reduction_size == 0:
            return torch.zeros((num_rows, num_cols), device=left.device, dtype=torch.float32)
        if (left.stride(0) == 0 and left.stride(1) == 0) or not _is_2d_strided(left):
            left = left.contiguous()
        if (right.stride(0) == 0 and right.stride(1) == 0) or not _is_2d_strided(right):
            right = right.contiguous()
        promote = left.dtype != right.dtype or cuda_wide_matmul_requires_fp32(left.dtype)
        dot_dtype = torch.float32 if promote else left.dtype
        precision = matmul_precision(dot_dtype)
        target = cuda_device_caps(left.device)
        budget = shared_memory_budget(target)
        plan = SCHEDULES.resolve_backward_gemm(
            num_rows,
            num_cols,
            reduction_size,
            dot_dtype,
            precision,
            budget,
            weight_operands=1,
            target=target,
        )
        output = empty_contiguous((num_rows, num_cols), device=left.device, dtype=torch.float32)
        tile = (plan.block_rows, plan.block_channels, plan.block_reduction, plan.input_precision)
        launch_program_tiles(
            kernel._factorized_fp32_mm,
            plan.grid[0],
            left,
            right,
            output,
            num_rows,
            num_cols,
            reduction_size,
            *left.stride(),
            *right.stride(),
            left.is_neg(),
            right.is_neg(),
            promote,
            *tile,
            num_warps=plan.num_warps,
            num_stages=plan.num_stages,
            grid_tail=plan.grid[1:],
        )
        return output


_factorized_linear_fp32_mm_op = torch.library.custom_op(
    "oops::_factorized_linear_fp32_mm",
    _run_factorized_linear_fp32_mm,
    mutates_args=(),
    device_types="cuda",
)


@_factorized_linear_fp32_mm_op.register_fake
def _factorized_linear_fp32_mm_fake(left: Tensor, right: Tensor) -> Tensor:
    return empty_contiguous((left.shape[0], right.shape[1]), device=left.device, dtype=torch.float32)


_FP32_MM_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
_FP32_MM_NEGATIVE_DISPATCH.impl("_factorized_linear_fp32_mm", torch.library.fallthrough_kernel)


def factorized_linear_fp32_mm(left: Tensor, right: Tensor) -> Tensor:
    r"""Contract 2D matrices into a float32 output using Triton GEMM."""
    if is_tracing(left) or functorch_transforms_active():
        if functorch_transforms_active() or not torch.is_grad_enabled():
            left, right = left.detach(), right.detach()
        return _factorized_linear_fp32_mm_op(left, right)
    return _run_factorized_linear_fp32_mm(left, right)


def _run_segmented_token_tangent_add(
    tangent: Tensor,
    left_tangent: Tensor,
    right_tangent: Tensor,
    token_offsets: Tensor,
    pair_offsets: Tensor,
    num_groups: int,
) -> Tensor:
    with cuda_device_context(tangent.device):
        if tangent.numel() == 0:
            return tangent.clone()
        tangent_c = tangent.contiguous().resolve_neg()
        left_c = left_tangent.contiguous().resolve_neg()
        right_c = right_tangent.contiguous().resolve_neg()
        token_offs_c = token_offsets.contiguous()
        pair_offs_c = pair_offsets.contiguous()
        out = empty_contiguous(tangent_c.shape, device=tangent_c.device, dtype=tangent_c.dtype)
        target = cuda_device_caps(tangent_c.device)
        sm_count = target.resources.multiprocessor_count or 128
        num_programs = sm_count * 2
        kernel._segmented_token_tangent_add.run(
            tangent_c,
            left_c,
            right_c,
            token_offs_c,
            pair_offs_c,
            out,
            token_offs_c.shape[0] - 1,
            num_groups,
            tangent_c.shape[1],
            num_programs,
            32,
            64,
            num_warps=4,
            grid=(num_programs,),
            warmup=False,
        )
        return out


_factorized_linear_segmented_tangent_add_op = torch.library.custom_op(
    "oops::_factorized_linear_segmented_tangent_add",
    _run_segmented_token_tangent_add,
    mutates_args=(),
    device_types="cuda",
)


@_factorized_linear_segmented_tangent_add_op.register_fake
def _factorized_linear_segmented_tangent_add_fake(tangent: Tensor, *_unused: object) -> Tensor:
    return empty_contiguous(tangent.shape, device=tangent.device, dtype=tangent.dtype)


_FP32_MM_NEGATIVE_DISPATCH.impl("_factorized_linear_segmented_tangent_add", torch.library.fallthrough_kernel)


def factorized_linear_segmented_tangent_add(
    tangent: Tensor,
    left_tangent: Tensor,
    right_tangent: Tensor,
    token_offsets: Tensor,
    pair_offsets: Tensor,
    num_groups: int,
) -> Tensor:
    r"""Add left and right segmented token tangents onto flattened pair tangent rows."""
    if is_tracing(tangent) or functorch_transforms_active():
        if functorch_transforms_active() or not torch.is_grad_enabled():
            tangent, left_tangent, right_tangent = tangent.detach(), left_tangent.detach(), right_tangent.detach()
        return _factorized_linear_segmented_tangent_add_op(
            tangent, left_tangent, right_tangent, token_offsets, pair_offsets, num_groups
        )
    return _run_segmented_token_tangent_add(
        tangent, left_tangent, right_tangent, token_offsets, pair_offsets, num_groups
    )
