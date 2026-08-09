# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from collections.abc import Iterator

import torch
import triton
from torch import Tensor

from oops.core import select_target_profile
from oops.runtime import (
    HALF_DTYPES,
    cuda_device_caps,
    cuda_device_context,
    native_matmul_fp16_accumulation_enabled,
    require_native_matmul_precision_state,
    resolve_neg_preserving_broadcast,
    supported_triton_dot_precision,
    unsupported,
)
from oops.runtime.operands import _kernel_operand
from oops.runtime.strided_bmm import triton_strided_bmm
from oops.runtime.weight_gradient import (
    DEFAULT_WEIGHT_GRADIENT_CONFIG,
    dense_weight_gradient,
    weight_gradient_workspace_bytes,
)

from ..layout import _copy_segment_metadata
from . import kernel
from .dispatch import _launch_segmented_outer
from .pair_outer_generic import _segmented_project_epilogue, triton_project_pair_outer_mean_backward_chunk
from .profiles import SEGMENTED_LEFT_TARGETS, SEGMENTED_SCHEDULES, SEGMENTED_WEIGHT_GRADIENT_TARGETS
from .projection_generic import triton_empty_outer_epilogue_channels
from .schedule import (
    CHUNK_DEPTH,
    SegmentedOuterProductMeanBackwardNeeds,
    SegmentedOuterProductMeanPhase,
    SegmentedOuterProductMeanPlan,
    SegmentedOuterProductMeanProblem,
    _descriptor_batches,
    _resident_left_tile,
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
        weight = _kernel_operand(weight)
        bias = _kernel_operand(bias)
        mask = _kernel_operand(mask)
        count_plan = _resolve_plan(problem, SegmentedOuterProductMeanPhase.COUNT, left.device)
        outer_plan = (
            _resolve_plan(problem, SegmentedOuterProductMeanPhase.OUTER, left.device) if left.shape[1] else None
        )
        pair_budget = count_plan.pair_chunk if outer_plan is None else min(outer_plan.pair_chunk, count_plan.pair_chunk)
        fp16_acc = weight.dtype is torch.float16 and native_matmul_fp16_accumulation_enabled(native_matmul_state)
        with torch.autocast("cuda", enabled=False):
            output = torch.empty((total_pair_cells, problem.output_channels), device=left.device, dtype=weight.dtype)
            for rows, chunks_device, descriptor_start, descriptor_end, pair_start, pair_count in _device_waves(
                msa_sizes_cpu, pair_offsets_cpu, pair_budget, left.device, outer_plan, problem.hidden_channels
            ):
                count = _count_wave(
                    mask, chunks_device, descriptor_start, descriptor_end, pair_count, count_plan, count_precision
                )
                features = _outer_wave(
                    left,
                    right,
                    rows,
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
        mask = _kernel_operand(mask)
        weight = _kernel_operand(weight)
        bias = _kernel_operand(bias)

        need_features = hidden_channels != 0
        needs = SegmentedOuterProductMeanBackwardNeeds(
            left=need_left and need_features,
            right=need_right and need_features,
            mask=need_mask and (need_features or not divide_before_projection),
            weight=need_weight and need_features,
            bias=need_bias,
            divide_before_projection=divide_before_projection,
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
        target = cuda_device_caps(anchor.device)
        feature_dtype = upstream.dtype if divide_before_projection else anchor.dtype
        native_half = feature_dtype == upstream.dtype and upstream.dtype in HALF_DTYPES
        weight_config = select_target_profile(
            DEFAULT_WEIGHT_GRADIENT_CONFIG,
            target=target,
            profiles=SEGMENTED_WEIGHT_GRADIENT_TARGETS if native_half else (),
        )
        plans = _backward_plans(problem, needs, anchor.device)
        pair_budget = min(plan.pair_chunk for plan in plans.values())
        count_plan = plans[SegmentedOuterProductMeanPhase.COUNT]
        if needs.weight:
            # The reduction sees one panel at a time, even for very large batches.
            panel_rows = min(pair_budget, problem.total_pair_cells)
            partial_bytes = weight_gradient_workspace_bytes(panel_rows, *weight_shape, weight_config, target)
            _, workspace = SEGMENTED_SCHEDULES.workspace_bytes(
                plans[SegmentedOuterProductMeanPhase.OUTER].config, target
            )
            pair_budget = min(
                pair_budget, problem.backward_pair_chunk(needs, workspace, weight_workspace=partial_bytes)
            )

        grad_left = anchor.new_empty((total_msa_rows, hidden_channels)) if need_left else None
        grad_right = anchor.new_empty((total_msa_rows, hidden_channels), dtype=torch.float32) if need_right else None
        grad_weight_acc = anchor.new_zeros(weight_shape, dtype=torch.float32) if need_weight else None
        grad_bias_acc = anchor.new_zeros((output_channels,), dtype=torch.float32) if needs.bias_requires_count else None
        grad_mask = torch.zeros_like(mask, dtype=torch.float32) if need_mask else None
        outer_plan = plans.get(SegmentedOuterProductMeanPhase.OUTER)
        mask_plan = plans.get(SegmentedOuterProductMeanPhase.MASK_BACKWARD)
        proj_fp16_acc = upstream.dtype is torch.float16 and native_matmul_fp16_accumulation_enabled(native_matmul_state)
        # Query and key waves use the same symmetric count; finish each phase before releasing its bounded workspace.
        with torch.autocast("cuda", enabled=False):
            for rows, chunks, descriptor_start, descriptor_end, pair_start, pair_count in _device_waves(
                msa_sizes_cpu, pair_offsets_cpu, pair_budget, anchor.device, outer_plan, hidden_channels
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
                if not divide_before_projection and (needs.weight or need_bias or needs.activation):
                    assert denominator is not None
                    scaled_grad_float = grad_query / denominator[:, None]
                    if grad_bias_acc is not None:
                        grad_bias_acc.add_(scaled_grad_float.sum(dim=0, dtype=torch.float32))
                    if needs.weight or needs.activation:
                        grad_projected = scaled_grad_float.to(upstream.dtype)
                    del scaled_grad_float
                if needs.activation:
                    _launch_segmented_activation_wave(
                        left,
                        right,
                        grad_projected,
                        weight,
                        count if divide_before_projection else None,
                        grad_left,
                        grad_right,
                        rows,
                        hidden_channels,
                        input_precision,
                        projection_precision,
                    )
                if needs.parameter_or_count:
                    features = None
                    if needs.weight or needs.mask:
                        features = _outer_wave(
                            left,
                            right,
                            rows,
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
                        # Parallelize the long pair reduction, keeping the cross-panel sum in FP32.
                        dense_weight_gradient(
                            grad_projected,
                            features,
                            accumulator=grad_weight_acc,
                            input_precision=projection_precision,
                            config=weight_config,
                        )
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
                del count, denominator, grad_query, grad_projected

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
    if problem.hidden_channels and (needs.mask or needs.weight):
        phases.append(SegmentedOuterProductMeanPhase.OUTER)
    if needs.mask:
        phases.append(SegmentedOuterProductMeanPhase.MASK_BACKWARD)
    return tuple(phases)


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
    msa_sizes_cpu: Tensor,
    pair_offsets_cpu: Tensor,
    pair_budget: int,
    device: torch.device,
    outer_plan: SegmentedOuterProductMeanPlan | None,
    hidden_channels: int,
) -> Iterator[tuple[tuple[tuple[int, ...], ...], Tensor, int, int, int, int]]:
    query_tile = 1
    if outer_plan is not None and outer_plan.config.block_rows % hidden_channels == 0:
        query_tile = outer_plan.config.block_rows // hidden_channels
    for shard, waves in _descriptor_batches(msa_sizes_cpu, pair_offsets_cpu, pair_budget, query_tile):
        chunks = _copy_segment_metadata(shard, device)
        for wave in waves:
            yield wave.host_rows, chunks, wave.descriptor_start, wave.descriptor_end, wave.pair_start, wave.pair_count


def _outer_wave(
    left: Tensor,
    right: Tensor,
    rows: tuple[tuple[int, ...], ...],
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
        max(row[CHUNK_DEPTH] for row in rows),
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
        unit_mask=mask.ndim == 0,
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


def _launch_segmented_activation_wave(
    left: Tensor,
    right: Tensor,
    grad_projected: Tensor,
    weight: Tensor,
    count: Tensor | None,
    grad_left: Tensor | None,
    grad_right: Tensor | None,
    rows: tuple[tuple[int, ...], ...],
    hidden: int,
    input_precision: str,
    projection_precision: str,
) -> None:
    # Each descriptor owns complete key rows. Its query gradients are final,
    # while successive query panels update the same FP32 key gradient.
    target = cuda_device_caps(grad_projected.device)
    left_tiles = select_target_profile(
        (), target=target, profiles=SEGMENTED_LEFT_TARGETS if left.dtype in HALF_DTYPES else ()
    )
    offset = 0
    for _, start, depth, tokens, query, queries, _, cells in rows:
        panel = slice(offset, offset + cells)
        offset += cells
        if depth == 0:
            continue
        pair = triton_project_pair_outer_mean_backward_chunk(
            grad_projected[panel].view(1, queries, tokens, -1),
            weight,
            None if count is None else count[panel].view(1, queries, tokens),
            projection_precision,
            outer_dtype=left.dtype,
            target=target,
        ).view(queries * hidden, tokens * hidden)
        sample = slice(start, start + depth * tokens)
        columns = slice(query * hidden, (query + queries) * hidden)
        if grad_left is not None:
            triton_strided_bmm(
                right[sample].view(depth, tokens * hidden),
                pair.T,
                out=grad_left[sample].view(depth, tokens * hidden)[:, columns],
                tile=_resident_left_tile(left_tiles, target, depth, queries * hidden, left.dtype),
                precision=input_precision,
            )
        if grad_right is not None:
            triton_strided_bmm(
                left[sample].view(depth, tokens * hidden)[:, columns],
                pair,
                out=grad_right[sample].view(depth, tokens * hidden),
                precision=input_precision,
                accumulate=query != 0,
            )
        del pair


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
