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

from collections.abc import Iterator

import torch
import triton
from torch import Tensor

from oops.runtime import (
    cuda_device_caps,
    cuda_device_context,
    native_matmul_fp16_accumulation_enabled,
    require_native_matmul_precision_state,
    resolve_neg_preserving_broadcast,
    supported_triton_dot_precision,
    unsupported,
)

from ..layout import _copy_segment_metadata
from . import kernel
from .dispatch import _launch_segmented_outer
from .pair_outer_generic import _segmented_project_epilogue
from .profiles import SEGMENTED_SCHEDULES
from .projection_generic import triton_empty_outer_epilogue_channels, triton_strided_bmm
from .schedule import (
    SegmentedOuterProductMeanBackwardNeeds,
    SegmentedOuterProductMeanPhase,
    SegmentedOuterProductMeanPlan,
    SegmentedOuterProductMeanProblem,
    _descriptor_batches,
)


def _forward(
    left: Tensor,
    right: Tensor,
    mask: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    msa_sizes_cpu: Tensor,
    pair_offsets_cpu: Tensor,
    input_precision: str,
    projection_precision: str,
    count_precision: str,
    native_matmul_state: int,
    divide_before_projection: bool,
    denominator_eps: float,
    clamp_denominator: bool,
) -> Tensor:
    with cuda_device_context(left.device):
        require_native_matmul_precision_state("outer_product_mean", native_matmul_state)
        total_pair_cells = _total_pair_cells(pair_offsets_cpu)
        if weight.shape[0] == 0:
            return weight.new_empty((total_pair_cells, 0))
        if left.shape[0] == 0 or (left.shape[1] == 0 and divide_before_projection):
            count = left.new_zeros((total_pair_cells, 1), dtype=torch.float32)
            return triton_empty_outer_epilogue_channels(
                count,
                weight.shape[0],
                bias,
                output_dtype=weight.dtype,
                divide_before_projection=divide_before_projection,
                denominator_eps=denominator_eps,
                clamp_denominator=clamp_denominator,
            )
        problem = SegmentedOuterProductMeanProblem(
            num_samples=msa_sizes_cpu.shape[0],
            total_msa_rows=left.shape[0],
            total_pair_cells=total_pair_cells,
            hidden_channels=left.shape[1],
            output_channels=weight.shape[0],
            dtype=left.dtype,
            projection_dtype=weight.dtype,
            input_precision=input_precision,
        )
        count_plan = _resolve_plan(problem, SegmentedOuterProductMeanPhase.COUNT, left.device)
        outer_plan = (
            _resolve_plan(problem, SegmentedOuterProductMeanPhase.OUTER, left.device) if left.shape[1] else None
        )
        pair_budget = count_plan.pair_chunk if outer_plan is None else min(outer_plan.pair_chunk, count_plan.pair_chunk)
        fp16_acc = weight.dtype is torch.float16 and native_matmul_fp16_accumulation_enabled(native_matmul_state)
        with torch.autocast("cuda", enabled=False):
            output = torch.empty((total_pair_cells, problem.output_channels), device=left.device, dtype=weight.dtype)
            for _, chunks_device, descriptor_start, descriptor_end, pair_start, pair_count in _device_waves(
                msa_sizes_cpu, pair_offsets_cpu, pair_budget, left.device
            ):
                count = _count_wave(
                    mask, chunks_device, descriptor_start, descriptor_end, pair_count, count_plan, count_precision
                )
                features = _outer_wave(
                    left,
                    right,
                    chunks_device,
                    descriptor_start,
                    descriptor_end,
                    pair_count,
                    problem,
                    outer_plan,
                    count if divide_before_projection else None,
                )
                _segmented_project_epilogue(
                    features,
                    weight,
                    count,
                    bias,
                    output[pair_start : pair_start + pair_count],
                    projection_precision=projection_precision,
                    fp16_acc=fp16_acc,
                    divide_before_projection=divide_before_projection,
                    denominator_eps=denominator_eps,
                    clamp_denominator=clamp_denominator,
                )
                del count, features
        return output


def _backward(
    upstream: Tensor,
    left: Tensor,
    right: Tensor,
    mask: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    msa_sizes_cpu: Tensor,
    pair_offsets_cpu: Tensor,
    anchor: Tensor,
    total_msa_rows: int,
    hidden_channels: int,
    output_channels: int,
    has_bias: bool,
    input_precision: str,
    projection_precision: str,
    count_precision: str,
    native_matmul_state: int,
    divide_before_projection: bool,
    denominator_eps: float,
    clamp_denominator: bool,
    bias_only: bool,
    need_left: bool,
    need_right: bool,
    need_mask: bool,
    need_weight: bool,
    need_bias: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    with cuda_device_context(left.device):
        require_native_matmul_precision_state("outer_product_mean", native_matmul_state)
        if bias_only:
            cotangent = resolve_neg_preserving_broadcast(upstream)
            axes = tuple(range(cotangent.ndim - 1))
            return None, None, None, None, cotangent.sum(dim=axes, dtype=torch.float32).to(upstream.dtype)

        upstream = upstream.contiguous().resolve_neg()
        left = left.resolve_neg().contiguous()
        right = right.resolve_neg().contiguous()
        mask = mask.resolve_neg().contiguous()
        weight = weight.resolve_neg().contiguous()
        bias = None if bias is None else bias.resolve_neg().contiguous()

        need_features = hidden_channels != 0
        needs = SegmentedOuterProductMeanBackwardNeeds(
            left=need_left and need_features,
            right=need_right and need_features,
            mask=need_mask and (need_features or not divide_before_projection),
            weight=need_weight and need_features,
            bias=need_bias,
            bias_requires_count=need_bias and not divide_before_projection,
        )
        weight_shape = (output_channels, hidden_channels * hidden_channels)
        if output_channels == 0 or total_msa_rows == 0 or not needs.bounded:
            empty_grad_bias = None
            if need_bias and has_bias:
                source = upstream
                if not divide_before_projection:
                    count = source.new_zeros((source.shape[0],), dtype=torch.float32)
                    source = source / _denominator(count, False, denominator_eps, clamp_denominator)[:, None]
                empty_grad_bias = source.sum(dim=0, dtype=torch.float32).to(upstream.dtype)
            return (
                anchor.new_zeros((total_msa_rows, hidden_channels)) if need_left else None,
                anchor.new_zeros((total_msa_rows, hidden_channels)) if need_right else None,
                mask.new_zeros((total_msa_rows,)) if need_mask else None,
                upstream.new_zeros(weight_shape) if need_weight else None,
                empty_grad_bias,
            )
        problem = SegmentedOuterProductMeanProblem(
            num_samples=msa_sizes_cpu.shape[0],
            total_msa_rows=total_msa_rows,
            total_pair_cells=upstream.shape[0],
            hidden_channels=hidden_channels,
            output_channels=output_channels,
            dtype=anchor.dtype,
            projection_dtype=upstream.dtype,
            input_precision=input_precision,
        )
        plans = _backward_plans(problem, needs, anchor.device)
        pair_budget = min(plan.pair_chunk for plan in plans.values())
        count_plan = plans[SegmentedOuterProductMeanPhase.COUNT]

        grad_left = anchor.new_empty((total_msa_rows, hidden_channels)) if need_left else None
        grad_right = anchor.new_zeros((total_msa_rows, hidden_channels), dtype=torch.float32) if need_right else None
        grad_weight_acc = anchor.new_zeros(weight_shape, dtype=torch.float32) if need_weight else None
        grad_bias_acc = anchor.new_zeros((output_channels,), dtype=torch.float32) if needs.bias_requires_count else None
        grad_mask = torch.zeros_like(mask, dtype=torch.float32) if need_mask else None
        outer_plan = plans.get(SegmentedOuterProductMeanPhase.OUTER)
        mask_plan = plans.get(SegmentedOuterProductMeanPhase.MASK_BACKWARD)
        pair_plan = plans.get(SegmentedOuterProductMeanPhase.PAIR_BACKWARD)
        proj_fp16_acc = upstream.dtype is torch.float16 and native_matmul_fp16_accumulation_enabled(native_matmul_state)
        act_fp16_acc = anchor.dtype is torch.float16 and native_matmul_fp16_accumulation_enabled(native_matmul_state)
        # Query and key waves use the same symmetric count; finish each phase before releasing its bounded workspace.
        with torch.autocast("cuda", enabled=False):
            for _, chunks, descriptor_start, descriptor_end, pair_start, pair_count in _device_waves(
                msa_sizes_cpu, pair_offsets_cpu, pair_budget, anchor.device
            ):
                count = _count_wave(
                    mask, chunks, descriptor_start, descriptor_end, pair_count, count_plan, count_precision
                )
                grad_query = upstream[pair_start : pair_start + pair_count]
                denominator = (
                    _denominator(count, divide_before_projection, denominator_eps, clamp_denominator)
                    if not divide_before_projection or needs.mask
                    else None
                )
                grad_projected = grad_query
                scaled_grad_float = None
                if not divide_before_projection and (needs.weight or need_bias or needs.activation):
                    assert denominator is not None
                    scaled_grad_float = grad_query / denominator[:, None]
                    if needs.weight or needs.activation:
                        grad_projected = scaled_grad_float.to(upstream.dtype)
                if pair_plan is not None:
                    grad_pair = anchor.new_empty((pair_count * hidden_channels * hidden_channels,))
                    _launch_pair_wave(
                        grad_projected,
                        weight,
                        count if divide_before_projection else None,
                        grad_pair,
                        chunks,
                        descriptor_start,
                        descriptor_end,
                        problem,
                        pair_plan,
                        projection_precision,
                    )
                    if grad_left is not None:
                        _launch_segmented_activation_wave(
                            right,
                            grad_pair,
                            grad_left,
                            chunks,
                            descriptor_start,
                            descriptor_end,
                            problem,
                            pair_plan,
                            input_precision,
                            act_fp16_acc,
                            transpose=False,
                        )
                    if grad_right is not None:
                        _launch_segmented_activation_wave(
                            left,
                            grad_pair,
                            grad_right,
                            chunks,
                            descriptor_start,
                            descriptor_end,
                            problem,
                            pair_plan,
                            input_precision,
                            act_fp16_acc,
                            transpose=True,
                        )
                    del grad_pair
                if needs.parameter_or_count:
                    features = None
                    if needs.weight or needs.mask:
                        features = _outer_wave(
                            left,
                            right,
                            chunks,
                            descriptor_start,
                            descriptor_end,
                            pair_count,
                            problem,
                            outer_plan,
                            count if divide_before_projection else None,
                        )
                    if needs.weight:
                        assert grad_weight_acc is not None and features is not None
                        triton_strided_bmm(
                            grad_projected.T,
                            features,
                            out=grad_weight_acc,
                            dot_dtype=upstream.dtype,
                            precision=projection_precision,
                            accumulate=True,
                        )
                    if grad_bias_acc is not None:
                        assert scaled_grad_float is not None
                        grad_bias_acc.add_(scaled_grad_float.sum(dim=0, dtype=torch.float32))
                    if needs.mask:
                        assert grad_mask is not None and features is not None and mask_plan is not None
                        assert denominator is not None
                        numerator = triton_strided_bmm(
                            features,
                            weight.T,
                            out_dtype=torch.float32 if divide_before_projection else upstream.dtype,
                            dot_dtype=upstream.dtype,
                            precision=projection_precision,
                            fp16_acc=proj_fp16_acc and not divide_before_projection,
                        )
                        grad_count = _grad_count_chunk(
                            grad_query,
                            numerator,
                            bias,
                            count,
                            denominator,
                            divide_before_projection,
                            denominator_eps,
                            clamp_denominator,
                        )
                        _launch_mask_wave(
                            grad_count,
                            mask,
                            grad_mask,
                            chunks,
                            descriptor_start,
                            descriptor_end,
                            mask_plan,
                            column=False,
                        )
                        # A split sample occupies one descriptor per wave; other descriptors own disjoint samples.
                        _launch_mask_wave(
                            grad_count,
                            mask,
                            grad_mask,
                            chunks,
                            descriptor_start,
                            descriptor_end,
                            mask_plan,
                            column=True,
                        )
                        del numerator, grad_count
                    del features
                del count, denominator, grad_query, grad_projected, scaled_grad_float

        grad_weight = None if grad_weight_acc is None else grad_weight_acc.to(upstream.dtype)
        if need_bias and divide_before_projection:
            grad_bias_acc = upstream.sum(dim=0, dtype=torch.float32)
        grad_bias = None if grad_bias_acc is None else grad_bias_acc.to(upstream.dtype)
        if grad_right is not None:
            grad_right = grad_right.to(anchor.dtype)
        return grad_left, grad_right, None if grad_mask is None else grad_mask.to(mask.dtype), grad_weight, grad_bias


def _required_backward_phases(
    problem: SegmentedOuterProductMeanProblem,
    needs: SegmentedOuterProductMeanBackwardNeeds,
) -> tuple[SegmentedOuterProductMeanPhase, ...]:
    phases: list[SegmentedOuterProductMeanPhase] = []
    if needs.bounded:
        phases.append(SegmentedOuterProductMeanPhase.COUNT)
    if needs.activation:
        phases.append(SegmentedOuterProductMeanPhase.PAIR_BACKWARD)
    if problem.hidden_channels and (needs.mask or needs.weight):
        phases.append(SegmentedOuterProductMeanPhase.OUTER)
    if needs.mask:
        phases.append(SegmentedOuterProductMeanPhase.MASK_BACKWARD)
    return tuple(dict.fromkeys(phases))


def _resolve_plan(
    problem: SegmentedOuterProductMeanProblem, phase: SegmentedOuterProductMeanPhase, device: torch.device
) -> SegmentedOuterProductMeanPlan:
    try:
        return SEGMENTED_SCHEDULES.resolve(problem, phase, target=cuda_device_caps(device))
    except ValueError as error:
        raise unsupported(
            "outer_product_mean",
            "has no launchable segmented plan",
            phase=phase.value,
            hidden_channels=problem.hidden_channels,
            output_channels=problem.output_channels,
        ) from error


def _resolve_backward_plan(
    problem: SegmentedOuterProductMeanProblem,
    phase: SegmentedOuterProductMeanPhase,
    needs: SegmentedOuterProductMeanBackwardNeeds,
    device: torch.device,
) -> SegmentedOuterProductMeanPlan:
    try:
        return SEGMENTED_SCHEDULES.resolve_backward(problem, phase, needs, target=cuda_device_caps(device))
    except ValueError as error:
        raise unsupported(
            "outer_product_mean",
            "has no launchable segmented backward plan within either workspace budget",
            phase=phase.value,
            hidden_channels=problem.hidden_channels,
            output_channels=problem.output_channels,
            needs=needs,
        ) from error


def _total_pair_cells(pair_offsets_cpu: Tensor) -> int:
    return int(pair_offsets_cpu[-1].item())


def _device_waves(
    msa_sizes_cpu: Tensor, pair_offsets_cpu: Tensor, pair_budget: int, device: torch.device
) -> Iterator[tuple[tuple[tuple[int, ...], ...], Tensor, int, int, int, int]]:
    for shard, waves in _descriptor_batches(msa_sizes_cpu, pair_offsets_cpu, pair_budget):
        chunks = _copy_segment_metadata(shard, device)
        for wave in waves:
            yield wave.host_rows, chunks, wave.descriptor_start, wave.descriptor_end, wave.pair_start, wave.pair_count


def _outer_wave(
    left: Tensor,
    right: Tensor,
    chunks: Tensor,
    descriptor_start: int,
    descriptor_end: int,
    pair_count: int,
    problem: SegmentedOuterProductMeanProblem,
    plan: SegmentedOuterProductMeanPlan | None,
    count: Tensor | None,
) -> Tensor:
    output = left.new_empty(
        (pair_count, problem.hidden_channels * problem.hidden_channels),
        dtype=left.dtype if count is None else problem.projection_dtype,
    )
    if problem.hidden_channels == 0:
        return output
    assert plan is not None
    left = left.resolve_neg().contiguous()
    right = right.resolve_neg().contiguous()
    chunks = chunks.resolve_neg().contiguous()
    effective_precision = supported_triton_dot_precision(plan.input_precision, cuda_device_caps(left.device))
    effective_plan = SegmentedOuterProductMeanPlan(
        plan.phase, plan.grid, plan.config, plan.pair_chunk, effective_precision
    )
    _launch_segmented_outer(
        kernel._segmented_outer_product_mean_outer_query_chunk,
        left,
        right,
        problem,
        effective_plan,
        count,
        output,
        chunks,
        descriptor_start,
        descriptor_end,
    )
    return output


def _count_wave(
    mask: Tensor,
    chunks: Tensor,
    descriptor_start: int,
    descriptor_end: int,
    pair_count: int,
    plan: SegmentedOuterProductMeanPlan,
    input_precision: str,
) -> Tensor:
    mask = mask.resolve_neg().contiguous()
    chunks = chunks.resolve_neg().contiguous()
    output = torch.empty((pair_count,), device=mask.device, dtype=torch.float32)
    effective_precision = supported_triton_dot_precision(input_precision, cuda_device_caps(mask.device))
    kernel._segmented_outer_product_mean_count_query_chunk[plan.grid](
        mask,
        output,
        chunks,
        descriptor_start,
        descriptor_end,
        plan.grid[0],
        plan.config.block_rows,
        plan.config.block_columns,
        plan.config.block_reduction,
        input_precision=effective_precision,
        pipeline_stages=plan.config.num_stages,
        num_warps=plan.config.num_warps,
        num_stages=plan.config.num_stages,
    )
    return output


def _denominator(
    count: Tensor, divide_before_projection: bool, denominator_eps: float, clamp_denominator: bool
) -> Tensor:
    if divide_before_projection:
        return count.clamp_min(1)
    denominator = count + denominator_eps
    return denominator.clamp_min(1) if clamp_denominator else denominator


def _backward_plans(
    problem: SegmentedOuterProductMeanProblem,
    needs: SegmentedOuterProductMeanBackwardNeeds,
    device: torch.device,
) -> dict[SegmentedOuterProductMeanPhase, SegmentedOuterProductMeanPlan]:
    return {
        phase: _resolve_backward_plan(problem, phase, needs, device)
        for phase in _required_backward_phases(problem, needs)
    }


def _launch_pair_wave(
    upstream_projected: Tensor,
    weight: Tensor,
    count: Tensor | None,
    grad_pair: Tensor,
    chunks: Tensor,
    descriptor_start: int,
    descriptor_end: int,
    problem: SegmentedOuterProductMeanProblem,
    plan: SegmentedOuterProductMeanPlan,
    projection_precision: str,
) -> None:
    upstream_projected = upstream_projected.resolve_neg().contiguous()
    weight = weight.resolve_neg().contiguous()
    chunks = chunks.resolve_neg().contiguous()
    effective_precision = supported_triton_dot_precision(
        projection_precision, cuda_device_caps(upstream_projected.device)
    )
    kernel._segmented_outer_product_mean_pair_backward_chunk[plan.grid](
        upstream_projected,
        weight,
        count,
        grad_pair,
        chunks,
        descriptor_start,
        descriptor_end,
        problem.hidden_channels,
        problem.output_channels,
        plan.grid[0],
        plan.config.block_rows,
        plan.config.block_columns,
        plan.config.block_reduction,
        input_precision=effective_precision,
        num_warps=plan.config.num_warps,
        num_stages=plan.config.num_stages,
    )


def _launch_segmented_activation_wave(
    activation: Tensor,
    grad_pair: Tensor,
    grad_activation: Tensor,
    chunks: Tensor,
    descriptor_start: int,
    descriptor_end: int,
    problem: SegmentedOuterProductMeanProblem,
    plan: SegmentedOuterProductMeanPlan,
    input_precision: str,
    fp16_acc: bool,
    *,
    transpose: bool,
) -> None:
    effective_precision = supported_triton_dot_precision(input_precision, cuda_device_caps(activation.device))
    kernel._segmented_outer_product_mean_activation_backward_chunk[plan.grid](
        activation,
        grad_pair,
        grad_activation,
        chunks,
        descriptor_start,
        descriptor_end,
        problem.hidden_channels,
        plan.grid[0],
        32,
        64,
        32,
        input_precision=effective_precision,
        fp16_acc=fp16_acc,
        transpose=transpose,
        num_warps=4,
        num_stages=2,
    )


def _launch_mask_wave(
    grad_count: Tensor,
    mask: Tensor,
    grad_mask: Tensor,
    chunks: Tensor,
    descriptor_start: int,
    descriptor_end: int,
    plan: SegmentedOuterProductMeanPlan,
    *,
    column: bool,
) -> None:
    grad_count = grad_count.resolve_neg().contiguous()
    mask = mask.resolve_neg().contiguous()
    chunks = chunks.resolve_neg().contiguous()
    kernel._segmented_outer_product_mean_mask_chunk[plan.grid](
        grad_count,
        mask,
        grad_mask,
        chunks,
        descriptor_start,
        descriptor_end,
        plan.grid[0],
        plan.config.block_rows,
        plan.config.block_reduction,
        columns_from_queries=column,
        num_warps=plan.config.num_warps,
    )


def _grad_count_chunk(
    upstream: Tensor,
    numerator: Tensor,
    bias: Tensor | None,
    count: Tensor,
    denominator: Tensor,
    divide_before_projection: bool,
    denominator_eps: float,
    clamp_denominator: bool,
) -> Tensor:
    rows, channels = upstream.shape
    columns = triton.next_power_of_2(min(1024, channels))
    block_rows = max(1, 1024 // columns)
    result = torch.empty_like(count)
    kernel._segmented_outer_product_mean_count_vjp[(triton.cdiv(rows, block_rows),)](
        upstream,
        numerator,
        count,
        denominator,
        bias if bias is not None else count,
        result,
        rows,
        channels,
        denominator_eps,
        divide_before_projection,
        clamp_denominator,
        bias is not None and not divide_before_projection,
        block_rows,
        columns,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return result
