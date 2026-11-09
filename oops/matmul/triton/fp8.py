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
from torch import Tensor
from triton.tools.tensor_descriptor import TensorDescriptor

from oops.core._math import _ceil_div
from oops.runtime import CUDA_MAX_GRID_YZ, INT32_MAX, cuda_device_context, unsupported
from oops.runtime.cuda import launch_program_tiles

from . import fp8_kernel
from .dispatch import _grouped_mm_weight_plan
from .fp8_layout import FP8_ROW_ALIGNMENT, FP8GroupLayout, FP8Rows, FP8Weight
from .kernel import _finish_weight_gradient
from .schedule import GroupedMMProblem

PROJECTION_ROWS = 64
PROJECTION_OUTPUTS = 128
PROJECTION_INPUTS = 128
_WEIGHT_WARPS = 4


def projection_programs(layout: FP8GroupLayout, groups: int, outputs: int, inputs: int) -> int:
    rows = layout.capacity
    if (
        not 0 < groups <= INT32_MAX
        or min(outputs, inputs) <= 0
        or max(rows, outputs, inputs) > INT32_MAX
        or inputs % 16
        or layout.alignment != FP8_ROW_ALIGNMENT
        or rows % layout.alignment
    ):
        raise unsupported("FP8 grouped projection", "requires aligned rows and int32 TMA coordinates")
    return rows // PROJECTION_ROWS * _ceil_div(outputs, PROJECTION_OUTPUTS)


def project(
    x: FP8Rows, w: FP8Weight, layout: FP8GroupLayout, *, transpose_weight: bool = False, compact_k: bool = False
) -> Tensor:
    r"""Project the occupied expert tiles into the reserved row layout."""
    del compact_k
    groups, outputs, inputs = w.shape
    if transpose_weight:
        outputs, inputs = inputs, outputs
        weight, scale = w.storage.columnwise_data, w.storage.columnwise_scale
    else:
        weight, scale = w.storage.rowwise_data, w.storage.rowwise_scale
    data, input_scale = x.rowwise_data, x.rowwise_scale
    if data is None or input_scale is None or weight is None or scale is None:
        raise ValueError("FP8 grouped projection requires encoded rows and weights in the selected orientation")
    programs = projection_programs(layout, groups, outputs, inputs)
    rows = layout.capacity
    output = data.new_empty((rows, outputs), dtype=x.prepared_dtype)
    if rows == 0:
        return output
    input_dtype = torch.float8_e5m2 if transpose_weight else torch.float8_e4m3fn
    with cuda_device_context(data.device):
        input_desc = TensorDescriptor.from_tensor(
            data.view(input_dtype).reshape(rows, inputs), [PROJECTION_ROWS, PROJECTION_INPUTS]
        )
        weight_desc = TensorDescriptor.from_tensor(
            weight.view(torch.float8_e4m3fn).reshape(groups, outputs, inputs),
            [1, PROJECTION_OUTPUTS, PROJECTION_INPUTS],
        )
        launch_program_tiles(
            fp8_kernel._project_mapped,
            programs,
            input_desc,
            weight_desc,
            layout.tiles,
            layout.starts,
            input_scale,
            scale,
            output,
            input_scale.stride(0),
            rows,
            layout.starts.shape[0] - 1,
            outputs,
            inputs,
            layout.alignment,
            PROJECTION_ROWS,
            PROJECTION_OUTPUTS,
            PROJECTION_INPUTS,
            num_warps=4,
            num_stages=3,
        )
    return output


def weight_gradient(
    x: FP8Rows,
    upstream: FP8Rows,
    layout: FP8GroupLayout,
    *,
    out: Tensor | None = None,
    expert_ids: Tensor | None = None,
    logical_shape: tuple[int, int, int] | None = None,
) -> Tensor:
    r"""Accumulate an aligned row window into the owned FP32 expert gradient."""
    rows = layout.capacity
    groups = layout.num_experts if expert_ids is None else expert_ids.numel()
    inputs, outputs = x.channels, upstream.channels
    device = layout.starts.device
    if expert_ids is not None and (
        expert_ids.ndim != 1
        or expert_ids.dtype not in (torch.int32, torch.int64)
        or expert_ids.device != device
        or not expert_ids.is_contiguous()
        or layout.starts.numel() != groups + 1
    ):
        raise ValueError("FP8 grouped weight gradient requires one integer expert ID per local group")
    shape = (layout.num_experts, outputs, inputs)
    store_layout: dict[str, int] = {}
    if logical_shape is not None:
        banks, logical_outputs_per_bank, logical_inputs = logical_shape
        if (
            min(logical_shape) <= 0
            or outputs % banks
            or outputs // banks < logical_outputs_per_bank
            or inputs < logical_inputs
        ):
            raise ValueError("FP8 grouped weight gradient logical banks must fit the encoded operands")
        physical_bank_width = outputs // banks
        shape = (layout.num_experts, banks * logical_outputs_per_bank, logical_inputs)
        if logical_outputs_per_bank != physical_bank_width or logical_inputs != inputs:
            store_layout = {
                "PHYSICAL_BANK_WIDTH": physical_bank_width,
                "LOGICAL_BANK_WIDTH": logical_outputs_per_bank,
                "LOGICAL_INPUTS": logical_inputs,
            }
    if out is not None and (
        out.shape != shape or out.device != device or out.dtype != torch.float32 or not out.is_contiguous()
    ):
        raise ValueError(
            "FP8 grouped weight gradient requires a contiguous FP32 accumulator with matching shape and device"
        )
    if rows == 0 or groups == 0:
        return torch.zeros(shape, device=device, dtype=torch.float32) if out is None else out
    data, input_scale = x.columnwise_data, x.columnwise_scale
    upstream_data, upstream_scale = upstream.columnwise_data, upstream.columnwise_scale
    if data is None or input_scale is None or upstream_data is None or upstream_scale is None:
        raise ValueError("FP8 grouped weight gradient requires both encoded column orientations")
    reduction_block = layout.alignment
    if min(inputs, outputs) <= 0 or rows > INT32_MAX or reduction_block != FP8_ROW_ALIGNMENT or rows % reduction_block:
        raise unsupported("FP8 grouped weight gradient", "requires aligned rows and int32 TMA coordinates")
    plan = _grouped_mm_weight_plan(GroupedMMProblem(rows, groups, inputs, outputs, x.prepared_dtype), device)
    if not plan.store_single_split:
        raise unsupported("FP8 grouped weight gradient", "requires the Hopper compact split schedule")
    config = plan.config
    output_block, input_block = config.weight_block_outputs, config.weight_block_inputs
    weight_tiles = plan.weight_tiles_per_group
    tile_elements = output_block * input_block
    bytes_per_tile = max(1, plan.scratch_rows_bound) * tile_elements * 4
    batch_tiles = min(weight_tiles, config.workspace_bytes // bytes_per_tile, CUDA_MAX_GRID_YZ)
    partial_row_stride = batch_tiles * tile_elements
    result = torch.zeros(shape, device=device, dtype=torch.float32) if out is None else out
    with cuda_device_context(device):
        blocks = rows // reduction_block
        input_desc = TensorDescriptor.from_tensor(
            data.view(torch.float8_e4m3fn).reshape(blocks, inputs, reduction_block), [1, input_block, reduction_block]
        )
        upstream_desc = TensorDescriptor.from_tensor(
            upstream_data.view(torch.float8_e5m2).reshape(blocks, outputs, reduction_block),
            [1, output_block, reduction_block],
        )
        partial = torch.empty((plan.scratch_rows_bound, partial_row_stride), device=device, dtype=torch.float32)
        multiple_waves = plan.experts_per_wave < groups
        total_offset = layout.starts[-1:] if multiple_waves else None
        for expert_begin in range(0, groups, plan.experts_per_wave):
            expert_end = min(expert_begin + plan.experts_per_wave, groups)
            wave_experts = expert_end - expert_begin
            offsets, wave_result = layout.starts, result
            wave_input_scale, wave_upstream_scale = input_scale, upstream_scale
            wave_expert_ids = expert_ids
            if multiple_waves:
                offsets = layout.starts[expert_begin : expert_end + 1]
                if expert_ids is None:
                    wave_result = result[expert_begin:expert_end]
                    wave_input_scale = input_scale[expert_begin:expert_end]
                    wave_upstream_scale = upstream_scale[expert_begin:expert_end]
                else:
                    wave_expert_ids = expert_ids[expert_begin:expert_end]
            store_options = (
                store_layout if wave_expert_ids is None else {**store_layout, "expert_ids_ptr": wave_expert_ids}
            )
            group_block = triton.next_power_of_2(wave_experts)
            partial_rows = min(plan.partial_rows_bound, wave_experts * plan.split_cap)
            finish_groups = max(1, min(plan.finish_groups_bound, wave_experts))
            # Aligned route offsets are bounded by rows. Narrow their arithmetic when
            # the expert table exceeds the number of lanes in a weight-gradient CTA.
            int32_offsets = group_block > 32 * _WEIGHT_WARPS
            for tile_begin in range(0, weight_tiles, batch_tiles):
                count = min(batch_tiles, weight_tiles - tile_begin)
                fp8_kernel._weight_partials[(count, partial_rows)](
                    input_desc,
                    upstream_desc,
                    offsets,
                    total_offset,
                    wave_input_scale,
                    wave_upstream_scale,
                    partial,
                    wave_result,
                    tile_begin,
                    partial_row_stride,
                    input_scale.stride(0),
                    upstream_scale.stride(0),
                    inputs,
                    outputs,
                    wave_experts,
                    group_block,
                    plan.split_cap,
                    config.split_rows,
                    plan.target_splits,
                    output_block,
                    input_block,
                    reduction_block,
                    out is not None,
                    int32_offsets,
                    num_warps=_WEIGHT_WARPS,
                    num_stages=3,
                    **store_options,
                )
                _finish_weight_gradient[(finish_groups, count, tile_elements // plan.finish_block_elements)](
                    partial,
                    offsets,
                    total_offset,
                    wave_result,
                    tile_begin,
                    partial_row_stride,
                    INPUTS=inputs,
                    OUTPUTS=outputs,
                    GROUPS=wave_experts,
                    GROUP_BLOCK=group_block,
                    SPLIT_CAP=plan.split_cap,
                    SPLIT_ROWS=config.split_rows,
                    TARGET_SPLITS=plan.target_splits,
                    OUTPUT_BLOCK=output_block,
                    INPUT_BLOCK=input_block,
                    STORE_SINGLE_SPLIT=True,
                    ELEMENT_BLOCK=plan.finish_block_elements,
                    ACCUMULATE=out is not None,
                    INT32_OFFSETS=int32_offsets,
                    num_warps=_WEIGHT_WARPS,
                    **store_options,
                )
    return result
