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

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.tools.tensor_descriptor import TensorDescriptor

from oops.core._math import _ceil_div
from oops.runtime import (
    CUDA_MAX_GRID_X,
    FLOAT32_DOT_IEEE,
    captured_native_matmul_precision_state,
    native_matmul_domain,
    require_native_matmul_precision_state,
    require_triton_dot_precision,
    triton_dot_precision,
)

from . import kernel
from .schedule import ROW_EXPERT_BLOCK, GroupedMMProjectionPlan, GroupedMMWeightPlan


def resolve_grouped_mm_precisions(dtype: torch.dtype) -> tuple[str, int]:
    state = captured_native_matmul_precision_state(native_matmul_domain(dtype))
    return triton_dot_precision(dtype, FLOAT32_DOT_IEEE, state), state


def _require_precision(dtype: torch.dtype, input_precision: str, native_matmul_state: int) -> None:
    require_native_matmul_precision_state("grouped_mm", native_matmul_state)
    require_triton_dot_precision("grouped_mm", dtype, FLOAT32_DOT_IEEE, input_precision)


def _broadcast_stride_constants(strides):
    return tuple(tl.constexpr(0) if stride == 0 else stride for stride in strides) if 0 in strides else strides


def _launch_forward(
    input: Tensor,
    weight: Tensor,
    row_offsets: Tensor,
    input_precision: str,
    plan: GroupedMMProjectionPlan,
    out: Tensor | None,
    output_dtype: torch.dtype | None,
) -> Tensor:
    input_strides = _broadcast_stride_constants(input.stride())
    weight_strides = _broadcast_stride_constants(weight.stride())
    output = (
        torch.empty((input.shape[0], weight.shape[1]), device=input.device, dtype=output_dtype or input.dtype)
        if out is None
        else out
    )
    if input.shape[0] == 0:
        return output
    config = plan.config
    tile_count = plan.tile_count
    grid = min(tile_count, CUDA_MAX_GRID_X)
    kernel._project_rows[(grid,)](
        input,
        weight,
        row_offsets,
        output,
        *input_strides,
        *weight_strides,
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
        NEGATIVE_PRODUCT=input.is_neg() != weight.is_neg(),
        INPUT_ROWS_BROADCAST=input.stride(0) == 0,
        num_warps=config.num_warps,
        num_stages=config.project_num_stages,
    )
    return output


def _launch_weight_gradients(
    grad_output: Tensor,
    input: Tensor,
    row_offsets: Tensor,
    input_precision: str,
    plan: GroupedMMWeightPlan,
    accumulator: Tensor | None,
    output_dtype: torch.dtype,
    *,
    reduction_rows: int,
    num_stages: int,
    descriptors: tuple[TensorDescriptor | None, TensorDescriptor | None],
) -> Tensor:
    device = input.device
    input_strides = _broadcast_stride_constants(input.stride())
    grad_output_strides = _broadcast_stride_constants(grad_output.stride())
    groups, outputs, inputs = row_offsets.shape[0] - 1, grad_output.shape[1], input.shape[1]
    rows = input.shape[0]
    # A full finish grid owns every tile, including empty experts.
    finish_empty = accumulator is None and rows > 0 and not plan.store_single_split
    allocate = torch.empty if rows else torch.zeros
    gradient = (
        allocate((groups, outputs, inputs), device=device, dtype=output_dtype) if accumulator is None else accumulator
    )
    if rows == 0:
        return gradient
    config = plan.config
    gradients, values = descriptors
    negative_product = input.is_neg() != grad_output.is_neg()
    tile_elements = config.weight_block_outputs * config.weight_block_inputs
    partial = (
        torch.empty(
            (plan.scratch_rows_bound, plan.batch_tiles, config.weight_block_outputs, config.weight_block_inputs),
            device=input.device,
            dtype=torch.float32,
        )
        if plan.finish_block_elements
        else gradient
    )
    partial_row_stride = plan.batch_tiles * tile_elements
    finish_slices = tile_elements // plan.finish_block_elements if plan.finish_block_elements else 0
    multiple_waves = plan.experts_per_wave < groups
    write_empty = plan.store_single_split and accumulator is None
    split_rows = max(config.split_rows, _ceil_div(rows, plan.target_splits))
    total_offset = row_offsets[-1:] if multiple_waves else None
    for expert_begin in range(0, groups, plan.experts_per_wave):
        expert_end = min(expert_begin + plan.experts_per_wave, groups)
        wave_experts = expert_end - expert_begin
        offsets, wave_gradient = row_offsets, gradient
        if multiple_waves:
            offsets = row_offsets[expert_begin : expert_end + 1]
            wave_gradient = gradient[expert_begin:expert_end]
        group_block = triton.next_power_of_2(wave_experts)
        partial_bound = _ceil_div(rows, split_rows) + wave_experts - 1 if write_empty else plan.partial_rows_bound
        partial_rows = min(partial_bound, wave_experts * plan.split_cap)
        finish_groups = min(plan.finish_groups_bound, wave_experts)
        for tile_begin in range(0, plan.weight_tiles_per_group, plan.batch_tiles):
            count = min(plan.batch_tiles, plan.weight_tiles_per_group - tile_begin)
            kernel._weight_partials[(count, partial_rows)](
                grad_output,
                input,
                offsets,
                total_offset,
                partial,
                wave_gradient,
                tile_begin,
                partial_row_stride,
                *grad_output_strides,
                *input_strides,
                gradients,
                values,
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
                USE_TMA=gradients is not None,
                NEGATIVE_PRODUCT=negative_product,
                STORE_SINGLE_SPLIT=plan.store_single_split,
                ACCUMULATE=accumulator is not None,
                num_warps=config.weight_num_warps,
                num_stages=num_stages,
            )
            if not finish_slices:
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
                num_warps=4,
            )
    return gradient
