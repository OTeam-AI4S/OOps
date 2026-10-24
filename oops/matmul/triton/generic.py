# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.tools.tensor_descriptor import TensorDescriptor

from oops.runtime import (
    CUDA_MAX_GRID_X,
    captured_native_matmul_precision_state,
    require_native_matmul_precision_state,
    require_triton_dot_precision,
    triton_dot_precision,
    triton_matmul_domain,
)
from oops.runtime.cuda import can_map_tma_matrix

from . import kernel
from .schedule import ROW_EXPERT_BLOCK, GroupedMMProjectionPlan, GroupedMMWeightPlan
from .sm90 import ProjectionDescriptors

# Signed local row offsets, read slot and write slot for an unfinished expert.
type WeightWindow = tuple[Tensor, Tensor, Tensor]


def resolve_grouped_mm_precisions(dtype: torch.dtype) -> tuple[str, int]:
    state = captured_native_matmul_precision_state(triton_matmul_domain(dtype))
    return triton_dot_precision(dtype, None, state), state


def _launch_forward(
    input: Tensor,
    weight: Tensor,
    row_offsets: Tensor,
    input_precision: str,
    plan: GroupedMMProjectionPlan,
    out: Tensor | None,
    weight_tail: Tensor | None,
    output_dtype: torch.dtype | None,
    *,
    descriptors: ProjectionDescriptors | None = None,
) -> Tensor:
    input_strides = _broadcast_stride_constants(input.stride())
    weight_strides = _broadcast_stride_constants(weight.stride())
    tail_arguments: dict[str, object] = {}
    if weight_tail is not None:
        tail_strides = _broadcast_stride_constants(weight_tail.stride())
        tail_arguments = {
            "tail_ptr": weight_tail,
            "tail_group_stride": tail_strides[0],
            "tail_output_stride": tail_strides[1],
            "tail_input_stride": tail_strides[2],
            "PAIRED_WEIGHT": True,
            "NEGATIVE_TAIL": weight_tail.is_neg(),
        }
    output = (
        torch.empty((input.shape[0], weight.shape[1]), device=input.device, dtype=output_dtype or input.dtype)
        if out is None
        else out
    )
    if input.shape[0] == 0:
        return output
    row_offsets = row_offsets.resolve_neg()
    config = plan.config
    tile_count = plan.tile_count
    grid = min(tile_count, CUDA_MAX_GRID_X)
    input_desc, weight_desc, tail_desc, weight_transposed, tail_transposed = (
        (None, None, None, False, False) if descriptors is None else descriptors
    )
    kernel._project_rows[(grid,)](
        input,
        weight,
        row_offsets,
        output,
        input_desc,
        weight_desc,
        tail_desc,
        *input_strides,
        *weight_strides,
        row_offsets.stride(0),
        tile_count,
        GRID_STRIDE=grid < tile_count,
        INPUTS=input.shape[1],
        OUTPUTS=weight.shape[1],
        GROUPS=weight.shape[0],
        GROUP_BLOCK=min(ROW_EXPERT_BLOCK, triton.next_power_of_2(weight.shape[0])),
        ROW_BLOCK=config.block_rows,
        OUTPUT_BLOCK=config.block_outputs,
        INPUT_BLOCK=config.block_inputs,
        PRECISION=input_precision,
        USE_TMA=descriptors is not None,
        WEIGHT_TRANSPOSED=weight_transposed,
        TAIL_TRANSPOSED=tail_transposed,
        NEGATIVE_INPUT=input.is_neg(),
        NEGATIVE_WEIGHT=weight.is_neg(),
        INPUT_ROWS_BROADCAST=input.stride(0) == 0,
        GROUP_M=config.group_m,
        num_warps=config.num_warps,
        num_stages=config.project_num_stages,
        **tail_arguments,
    )
    return output


def _launch_weight_gradients(
    upstream: Tensor,
    input: Tensor,
    row_offsets: Tensor,
    input_precision: str,
    plan: GroupedMMWeightPlan,
    accumulator: Tensor | tuple[Tensor, Tensor] | None,
    output_dtype: torch.dtype,
    paired: bool,
    *,
    reduction_rows: int,
    num_stages: int,
    descriptors: tuple[TensorDescriptor | None, TensorDescriptor | None],
    window: WeightWindow | None = None,
) -> Tensor | tuple[Tensor, Tensor]:
    device = input.device
    row_offsets = row_offsets.resolve_neg()
    input_strides = _broadcast_stride_constants(input.stride())
    upstream_strides = _broadcast_stride_constants(upstream.stride())
    offsets_stride = row_offsets.stride(0)
    groups, outputs, inputs = row_offsets.shape[0] - 1, upstream.shape[1], input.shape[1]
    rows = input.shape[0]
    # A full finish grid owns every tile, including empty experts.
    finish_empty = accumulator is None and rows > 0 and not plan.store_single_split
    result: Tensor | tuple[Tensor, Tensor]
    if accumulator is None:
        if paired:
            shape = (groups, outputs // 2, inputs)
            result = (
                torch.empty(shape, device=device, dtype=output_dtype),
                torch.empty(shape, device=device, dtype=output_dtype),
            )
            if not rows:
                torch._foreach_zero_(list(result))
        else:
            allocate = torch.empty if rows else torch.zeros
            result = allocate((groups, outputs, inputs), device=device, dtype=output_dtype)
    else:
        result = accumulator
    if rows == 0:
        return result
    gradient, up_gradient = result if isinstance(result, tuple) else (result, None)
    config = plan.config
    upstream_desc, values_desc = descriptors
    negative_product = input.is_neg() != upstream.is_neg()
    tile_elements = config.weight_block_outputs * config.weight_block_inputs
    split_rows = max(config.split_rows, triton.cdiv(rows, plan.target_splits))
    # The total number of rows bounds every expert, including in later waves.
    direct = plan.store_single_split and (plan.split_cap == 1 or rows <= split_rows)
    batch_tiles = min(plan.weight_tiles_per_group, CUDA_MAX_GRID_X) if direct else plan.batch_tiles
    partial_row_stride = batch_tiles * tile_elements
    partial = None
    if not direct:
        partial = torch.empty((plan.scratch_rows_bound, partial_row_stride), device=input.device, dtype=torch.float32)
    finish_slices = tile_elements // plan.finish_block_elements
    multiple_waves = plan.experts_per_wave < groups
    write_empty = plan.store_single_split and accumulator is None
    total_offset = row_offsets[-1:] if multiple_waves else None
    for expert_begin in range(0, groups, plan.experts_per_wave):
        expert_end = min(expert_begin + plan.experts_per_wave, groups)
        wave_experts = expert_end - expert_begin
        offsets, wave_gradient, wave_up_gradient = row_offsets, gradient, up_gradient
        if multiple_waves:
            offsets = row_offsets[expert_begin : expert_end + 1]
            wave_gradient = gradient[expert_begin:expert_end]
            wave_up_gradient = None if up_gradient is None else up_gradient[expert_begin:expert_end]
        window_args: dict[str, object] = {}
        if window is not None:
            positions, previous, following = window
            window_args = {
                "positions_ptr": positions[expert_begin : expert_end + 1],
                "previous_ptr": previous,
                "following_ptr": following,
                "window_rows": rows,
            }
        grad_desc = up_grad_desc = None
        if (
            upstream_desc is not None
            and accumulator is not None
            and window is None
            and (not paired or outputs % (2 * config.weight_block_outputs) == 0)
            and can_map_tma_matrix(wave_gradient)
            and (wave_up_gradient is None or can_map_tma_matrix(wave_up_gradient))
        ):
            block = [1, config.weight_block_outputs, config.weight_block_inputs]
            grad_desc = TensorDescriptor.from_tensor(wave_gradient, block)
            if wave_up_gradient is not None:
                up_grad_desc = TensorDescriptor.from_tensor(wave_up_gradient, block)
        group_block = triton.next_power_of_2(wave_experts)
        partial_bound = triton.cdiv(rows, split_rows) + wave_experts - 1 if write_empty else plan.partial_rows_bound
        partial_rows = wave_experts if direct else min(partial_bound, wave_experts * plan.split_cap)
        finish_groups = max(1, min(plan.finish_groups_bound, wave_experts))
        for tile_begin in range(0, plan.weight_tiles_per_group, batch_tiles):
            count = min(batch_tiles, plan.weight_tiles_per_group - tile_begin)
            kernel._weight_partials[(count, partial_rows)](
                upstream,
                input,
                offsets,
                total_offset,
                partial,
                wave_gradient,
                tile_begin,
                partial_row_stride,
                *upstream_strides,
                *input_strides,
                offsets_stride,
                upstream_desc,
                values_desc,
                INPUTS=inputs,
                OUTPUTS=outputs,
                GROUPS=wave_experts,
                GROUP_BLOCK=group_block,
                SPLIT_CAP=plan.split_cap,
                SPLIT_ROWS=config.split_rows,
                TARGET_SPLITS=plan.target_splits,
                OUTPUT_BLOCK=config.weight_block_outputs,
                INPUT_BLOCK=config.weight_block_inputs,
                REDUCTION_BLOCK=reduction_rows,
                PRECISION=input_precision,
                USE_TMA=upstream_desc is not None,
                NEGATIVE_PRODUCT=negative_product,
                STORE_SINGLE_SPLIT=plan.store_single_split,
                ACCUMULATE=accumulator is not None,
                GROUP_M=config.group_m if direct else 1,
                up_ptr=wave_up_gradient,
                grad_desc=grad_desc,
                up_grad_desc=up_grad_desc,
                PAIRED=paired,
                num_warps=config.weight_num_warps,
                num_stages=num_stages,
                **window_args,
            )
            if direct:
                continue
            kernel._finish_weight_gradient[(finish_groups, count, finish_slices)](
                partial,
                offsets,
                total_offset,
                wave_gradient,
                tile_begin,
                partial_row_stride,
                INPUTS=inputs,
                OUTPUTS=outputs,
                GROUPS=wave_experts,
                GROUP_BLOCK=group_block,
                SPLIT_CAP=plan.split_cap,
                SPLIT_ROWS=config.split_rows,
                TARGET_SPLITS=plan.target_splits,
                OUTPUT_BLOCK=config.weight_block_outputs,
                INPUT_BLOCK=config.weight_block_inputs,
                STORE_SINGLE_SPLIT=plan.store_single_split,
                ELEMENT_BLOCK=plan.finish_block_elements,
                ACCUMULATE=accumulator is not None,
                ZERO_EMPTY=finish_empty,
                offsets_stride=offsets_stride,
                up_ptr=wave_up_gradient,
                PAIRED=paired,
                num_warps=4,
                **window_args,
            )
    return result


def _require_precision(dtype: torch.dtype, input_precision: str, native_matmul_state: int) -> None:
    require_native_matmul_precision_state("grouped_mm", native_matmul_state)
    require_triton_dot_precision("grouped_mm", dtype, None, input_precision)


def _broadcast_stride_constants(strides):
    return tuple(tl.constexpr(0) if stride == 0 else stride for stride in strides) if 0 in strides else strides
