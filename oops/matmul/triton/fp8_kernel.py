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

import triton
import triton.language as tl

from .kernel import _group_split_counts, _store_weight_gradient


@triton.jit
def _project_mapped(
    input_desc,
    weight_desc,
    tiles_ptr,
    starts_ptr,
    input_scale_ptr,
    weight_scale_ptr,
    output_ptr,
    INPUT_SCALE_STRIDE: tl.constexpr,
    ROWS: tl.constexpr,
    LAYOUT_GROUPS: tl.constexpr,
    OUTPUTS: tl.constexpr,
    INPUTS: tl.constexpr,
    ALIGNMENT: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
    OUTPUT_BLOCK: tl.constexpr,
    INPUT_BLOCK: tl.constexpr,
    program_start=None,
):
    tile = tl.program_id(0)
    if program_start is not None:
        tile = tile.to(tl.int64) + tl.cast(program_start, tl.int64)
    columns: tl.constexpr = triton.cdiv(OUTPUTS, OUTPUT_BLOCK)
    row = (tile // columns * ROW_BLOCK).to(tl.int32)
    # Only the reserved tail can be outside the device-computed expert extent.
    if row >= ROWS - (LAYOUT_GROUPS - 1) * ALIGNMENT:  # noqa: SIM102
        if row >= tl.load(starts_ptr + LAYOUT_GROUPS):
            return
    column = (tile % columns * OUTPUT_BLOCK).to(tl.int32)
    group = tl.load(tiles_ptr + 4 * (ROWS // ALIGNMENT) + row // ALIGNMENT)
    scale = tl.load(input_scale_ptr + group * INPUT_SCALE_STRIDE) * tl.load(weight_scale_ptr + group)
    result = tl.zeros((ROW_BLOCK, OUTPUT_BLOCK), tl.float32)
    for step in tl.range(triton.cdiv(INPUTS, INPUT_BLOCK), num_stages=3):
        channel = step * INPUT_BLOCK
        left = input_desc.load([row, channel])
        right = weight_desc.load([group, column, channel]).reshape(OUTPUT_BLOCK, INPUT_BLOCK)
        result += tl.dot(left, right.T)
    rows = row + tl.arange(0, ROW_BLOCK)
    outputs = column + tl.arange(0, OUTPUT_BLOCK)
    tl.store(
        output_ptr + rows[:, None].to(tl.int64) * OUTPUTS + outputs[None, :],
        result * scale,
        outputs[None, :] < OUTPUTS,
    )


@triton.jit(do_not_specialize=["tile_begin", "partial_row_stride"])
def _weight_partials(
    input_desc,
    upstream_desc,
    offsets_ptr,
    total_offset_ptr,
    input_scale_ptr,
    upstream_scale_ptr,
    partial_ptr,
    output_ptr,
    tile_begin,
    partial_row_stride,
    INPUT_SCALE_STRIDE: tl.constexpr,
    UPSTREAM_SCALE_STRIDE: tl.constexpr,
    INPUTS: tl.constexpr,
    OUTPUTS: tl.constexpr,
    GROUPS: tl.constexpr,
    GROUP_BLOCK: tl.constexpr,
    SPLIT_CAP: tl.constexpr,
    SPLIT_ROWS: tl.constexpr,
    TARGET_SPLITS: tl.constexpr,
    OUTPUT_BLOCK: tl.constexpr,
    INPUT_BLOCK: tl.constexpr,
    REDUCTION_BLOCK: tl.constexpr,
    ACCUMULATE: tl.constexpr,
    INT32_OFFSETS: tl.constexpr,
    expert_ids_ptr=None,
    PHYSICAL_BANK_WIDTH: tl.constexpr = 0,
    LOGICAL_BANK_WIDTH: tl.constexpr = 0,
    LOGICAL_INPUTS: tl.constexpr = 0,
):
    local_tile = tl.program_id(0).to(tl.int64)
    rank = tl.program_id(1)
    counts = _group_split_counts(
        offsets_ptr, total_offset_ptr, GROUPS, GROUP_BLOCK, SPLIT_ROWS, SPLIT_CAP, TARGET_SPLITS, INT32_OFFSETS
    )
    prefix = tl.cumsum(counts)
    if rank >= tl.sum(counts):
        return
    experts = tl.arange(0, GROUP_BLOCK)
    group = tl.sum(((rank >= prefix) & (experts < GROUPS)).to(tl.int32))
    preceding = tl.sum(tl.where(experts < group, counts, 0))
    splits = tl.sum(tl.where(experts == group, counts, 0))
    split = rank - preceding
    input_tiles: tl.constexpr = triton.cdiv(INPUTS, INPUT_BLOCK)
    tile = tile_begin.to(tl.int64) + local_tile
    column = (tile // input_tiles * OUTPUT_BLOCK).to(tl.int32)
    channel = (tile % input_tiles * INPUT_BLOCK).to(tl.int32)
    first = (tl.load(offsets_ptr + group) // REDUCTION_BLOCK).to(tl.int32)
    last = (tl.load(offsets_ptr + group + 1) // REDUCTION_BLOCK).to(tl.int32)
    result = tl.zeros((OUTPUT_BLOCK, INPUT_BLOCK), tl.float32)
    for row in tl.range(first + split, last, splits, num_stages=3):
        upstream = upstream_desc.load([row, column, 0]).reshape(OUTPUT_BLOCK, REDUCTION_BLOCK)
        values = input_desc.load([row, channel, 0]).reshape(INPUT_BLOCK, REDUCTION_BLOCK)
        result += tl.dot(upstream, values.T)
    if expert_ids_ptr is None:
        expert = group
    else:
        expert = tl.load(expert_ids_ptr + group).to(tl.int64)
    result *= tl.load(input_scale_ptr + expert * INPUT_SCALE_STRIDE) * tl.load(
        upstream_scale_ptr + expert * UPSTREAM_SCALE_STRIDE
    )
    i = tl.arange(0, OUTPUT_BLOCK)
    j = tl.arange(0, INPUT_BLOCK)
    if splits == 1:
        _store_weight_gradient(
            result,
            output_ptr,
            None,
            expert,
            (column + i)[:, None],
            (channel + j)[None, :],
            INPUTS,
            OUTPUTS,
            ACCUMULATE,
            False,
            PHYSICAL_BANK_WIDTH,
            LOGICAL_BANK_WIDTH,
            LOGICAL_INPUTS,
        )
    else:
        scratch = tl.sum(tl.where((experts < group) & (counts > 1), counts, 0)) + split
        position = (
            scratch.to(tl.int64) * partial_row_stride
            + local_tile * OUTPUT_BLOCK * INPUT_BLOCK
            + i[:, None] * INPUT_BLOCK
            + j[None, :]
        )
        tl.store(partial_ptr + position, result)
