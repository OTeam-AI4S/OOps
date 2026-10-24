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

from oops.core.triton import negate_float_bits, round_tf32
from oops.feedforward.triton.swiglu_projection import swiglu_terms
from oops.matmul.triton import grouped_row_tile


@triton.jit(do_not_specialize=["count"])
def _silu_product(
    projections,
    grad,
    activation,
    count,
    HIDDEN: tl.constexpr,
    ACTIVATION_ROW_STRIDE: tl.constexpr,
    NEED_ACTIVATION: tl.constexpr,
    NEED_GATE: tl.constexpr,
    NEED_UP: tl.constexpr,
    GATE_ONLY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    valid = index < count
    row, column = index // HIDDEN, index % HIDDEN
    offset = index if GATE_ONLY else row * (2 * HIDDEN) + column
    g = tl.load(projections + offset, valid, other=0).to(tl.float32)
    u = tl.load(projections + offset + HIDDEN, valid, other=0).to(tl.float32) if NEED_ACTIVATION or NEED_GATE else g
    dy = tl.load(grad + index, valid, other=0).to(tl.float32) if NEED_GATE or NEED_UP else g
    a, dg, du = swiglu_terms(g, u, dy, NEED_ACTIVATION, NEED_GATE, NEED_UP)
    if NEED_ACTIVATION:
        tl.store(activation + row * ACTIVATION_ROW_STRIDE + column, a, valid)
    if NEED_GATE:
        tl.store(projections + offset, dg, valid)
    if NEED_UP:
        up_offset = offset if GATE_ONLY else offset + HIDDEN
        tl.store(projections + up_offset, du, valid)


@triton.jit
def _grouped_gate_up(
    input_ptr,
    gate_ptr,
    up_ptr,
    offsets_ptr,
    upstream_ptr,
    activation_ptr,
    gradient_ptr,
    input_desc,
    gate_desc,
    up_desc,
    input_row_stride,
    input_channel_stride,
    gate_group_stride,
    gate_output_stride,
    gate_input_stride,
    up_group_stride,
    up_output_stride,
    up_input_stride,
    tile_count,
    GRID_STRIDE: tl.constexpr,
    CHANNELS: tl.constexpr,
    HIDDEN: tl.constexpr,
    GROUPS: tl.constexpr,
    GROUP_BLOCK: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
    OUTPUT_BLOCK: tl.constexpr,
    INPUT_BLOCK: tl.constexpr,
    PRECISION: tl.constexpr,
    NEED_ACTIVATION: tl.constexpr,
    NEED_GATE: tl.constexpr,
    NEED_UP: tl.constexpr,
    SEPARATE_PROJECTIONS: tl.constexpr,
    USE_TMA: tl.constexpr,
    GATE_TRANSPOSED: tl.constexpr,
    UP_TRANSPOSED: tl.constexpr,
    PAIRED_WEIGHTS: tl.constexpr,
    NEGATIVE_GATE: tl.constexpr,
    NEGATIVE_UP: tl.constexpr,
):
    tile_dtype: tl.constexpr = tl.int64 if GRID_STRIDE else tl.int32
    first = tl.program_id(0).to(tile_dtype)
    stride = tl.num_programs(0)
    steps = tl.cdiv(tile_count - first, stride) if GRID_STRIDE else 1
    for step in range(steps):
        program = first + tl.cast(step, tile_dtype) * stride
        column_tiles: tl.constexpr = triton.cdiv(HIDDEN, OUTPUT_BLOCK)
        row_tile, output_tile = program // column_tiles, program % column_tiles
        group, row_start, last = grouped_row_tile(offsets_ptr, row_tile, GROUPS, GROUP_BLOCK, ROW_BLOCK)
        if row_start < last:
            column_start = output_tile.to(tl.int64) * OUTPUT_BLOCK
            rows = row_start + tl.arange(0, ROW_BLOCK)
            if SEPARATE_PROJECTIONS:
                columns = column_start + tl.arange(0, OUTPUT_BLOCK)
                gate = tl.zeros((ROW_BLOCK, OUTPUT_BLOCK), tl.float32)
                if NEED_ACTIVATION or NEED_GATE:
                    up = tl.zeros((ROW_BLOCK, OUTPUT_BLOCK), tl.float32)
            else:
                column_lane = tl.arange(0, 2 * OUTPUT_BLOCK)
                columns = column_start + (tl.arange(0, OUTPUT_BLOCK) if PAIRED_WEIGHTS else column_lane // 2)
                result = tl.zeros((ROW_BLOCK, 2 * OUTPUT_BLOCK), tl.float32)
            contraction = tl.arange(0, INPUT_BLOCK)
            for begin in range(triton.cdiv(CHANNELS, INPUT_BLOCK)):
                channel_start = tl.cast(begin, tl.int64) * INPUT_BLOCK
                if USE_TMA:
                    left = input_desc.load([row_start.to(tl.int32), channel_start.to(tl.int32)])
                else:
                    channels = (channel_start + contraction).to(tl.int64)
                    left = tl.load(
                        input_ptr + rows[:, None] * input_row_stride + channels[None, :] * input_channel_stride,
                        (rows[:, None] < last) & (channels[None, :] < CHANNELS),
                        other=0.0,
                    )
                    gate_address = (
                        gate_ptr
                        + group.to(tl.int64) * gate_group_stride
                        + channels[:, None] * gate_input_stride
                        + columns[None, :] * gate_output_stride
                    )
                    up_address = (
                        up_ptr
                        + group.to(tl.int64) * up_group_stride
                        + channels[:, None] * up_input_stride
                        + columns[None, :] * up_output_stride
                    )
                    weight_live = (channels[:, None] < CHANNELS) & (columns[None, :] < HIDDEN)
                    if PRECISION == "tf32":
                        left = round_tf32(left)
                if SEPARATE_PROJECTIONS:
                    if USE_TMA and GATE_TRANSPOSED:
                        right = gate_desc.load([group, channel_start.to(tl.int32), column_start.to(tl.int32)]).reshape(
                            INPUT_BLOCK, OUTPUT_BLOCK
                        )
                    elif USE_TMA:
                        right = (
                            gate_desc.load([group, column_start.to(tl.int32), channel_start.to(tl.int32)])
                            .reshape(OUTPUT_BLOCK, INPUT_BLOCK)
                            .T
                        )
                    else:
                        right = tl.load(gate_address, weight_live, other=0.0)
                    if PRECISION == "tf32":
                        right = round_tf32(right)
                    gate = tl.dot(left, right, gate, input_precision=PRECISION)
                    if NEED_ACTIVATION or NEED_GATE:
                        if USE_TMA and UP_TRANSPOSED:
                            right = up_desc.load(
                                [group, channel_start.to(tl.int32), column_start.to(tl.int32)]
                            ).reshape(INPUT_BLOCK, OUTPUT_BLOCK)
                        elif USE_TMA:
                            right = (
                                up_desc.load([group, column_start.to(tl.int32), channel_start.to(tl.int32)])
                                .reshape(OUTPUT_BLOCK, INPUT_BLOCK)
                                .T
                            )
                        else:
                            right = tl.load(up_address, weight_live, other=0.0)
                        if PRECISION == "tf32":
                            right = round_tf32(right)
                        up = tl.dot(left, right, up, input_precision=PRECISION)
                elif PAIRED_WEIGHTS:
                    right_gate = tl.load(gate_address, weight_live, other=0.0)
                    right_up = tl.load(up_address, weight_live, other=0.0)
                    right = tl.reshape(tl.join(right_gate, right_up), (INPUT_BLOCK, 2 * OUTPUT_BLOCK))
                    result = tl.dot(left, right, result, input_precision=PRECISION)
                else:
                    address = tl.where((column_lane[None, :] & 1) != 0, up_address, gate_address)
                    right = tl.load(address, weight_live, other=0.0)
                    if PRECISION == "tf32":
                        right = round_tf32(right)
                    result = tl.dot(left, right, result, input_precision=PRECISION)
            if not SEPARATE_PROJECTIONS:
                gate, up = tl.split(tl.reshape(result, (ROW_BLOCK, OUTPUT_BLOCK, 2)))
            if NEGATIVE_GATE:
                gate = tl.where(gate == 0, gate, negate_float_bits(gate))
            gate = gate.to(input_ptr.dtype.element_ty).to(tl.float32)
            if NEED_ACTIVATION or NEED_GATE:
                if NEGATIVE_UP:
                    up = tl.where(up == 0, up, negate_float_bits(up))
                up = up.to(input_ptr.dtype.element_ty).to(tl.float32)
            else:
                up = gate
            output_columns = column_start + tl.arange(0, OUTPUT_BLOCK)
            active = (rows[:, None] < last) & (output_columns[None, :] < HIDDEN)
            offset = rows[:, None] * HIDDEN + output_columns[None, :]
            dy = tl.load(upstream_ptr + offset, active, 0).to(tl.float32) if NEED_GATE or NEED_UP else gate
            a, dg, du = swiglu_terms(gate, up, dy, NEED_ACTIVATION, NEED_GATE, NEED_UP)
            if NEED_ACTIVATION:
                destination = upstream_ptr if activation_ptr is None else activation_ptr
                tl.store(destination + offset, a, active)
            if NEED_GATE or NEED_UP:
                GRADIENT_COLUMNS: tl.constexpr = 2 * HIDDEN if NEED_GATE and NEED_UP else HIDDEN
                gradient_offset = rows[:, None] * GRADIENT_COLUMNS + output_columns[None, :]
                if NEED_GATE:
                    tl.store(gradient_ptr + gradient_offset, dg, active)
                if NEED_UP:
                    UP_OFFSET: tl.constexpr = HIDDEN if NEED_GATE else 0
                    tl.store(gradient_ptr + gradient_offset + UP_OFFSET, du, active)
