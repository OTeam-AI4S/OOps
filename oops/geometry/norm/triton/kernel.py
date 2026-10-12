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
from triton.language.extra.cuda import libdevice

from oops.core.triton import row_offset


@triton.jit
def _dense_rows(program_start, block_rows: tl.constexpr):
    tile = tl.program_id(0).to(tl.int64)
    if program_start is not None:
        tile += tl.cast(program_start, tl.int64)
    return tile * block_rows + tl.arange(0, block_rows)


@triton.jit
def _smoothed_vector_norm_dense_forward(
    vectors,
    output,
    rows,
    WIDTH: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    DOUBLE: tl.constexpr,
    VEC_SHAPE: tl.constexpr,
    VEC_STRIDES: tl.constexpr,
    CHANNEL_STRIDE: tl.constexpr,
    program_start=None,
):
    row = _dense_rows(program_start, BLOCK_ROWS)
    widths = tl.full(row.shape, WIDTH, tl.int64)
    strides = tl.full(row.shape, CHANNEL_STRIDE, tl.int64)
    _store_norm(
        vectors,
        output,
        row,
        row_offset(row, VEC_SHAPE, VEC_STRIDES),
        widths,
        strides,
        row < rows,
        WIDTH,
        EPS,
        BLOCK_C,
        DOUBLE,
    )


@triton.jit
def _store_norm(
    vectors,
    output,
    row,
    base,
    widths,
    stride,
    live,
    loop_width,
    EPS: tl.constexpr,
    BLOCK_C: tl.constexpr,
    DOUBLE: tl.constexpr,
):
    channels = tl.arange(0, BLOCK_C)
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    square_sum = tl.full((base.shape[0],), 0, work)
    for start in range(0, tl.cdiv(loop_width, BLOCK_C)):
        index = tl.cast(start, tl.int64) * BLOCK_C + channels
        values = tl.load(
            vectors + base[:, None] + index[None, :] * stride[:, None],
            live[:, None] & (index[None, :] < widths[:, None]),
            0,
        ).to(work)
        square_sum += tl.sum(values * values, 1)
    norm = libdevice.sqrt(square_sum + tl.full(square_sum.shape, EPS, work))
    tl.store(output + row, norm, live)


@triton.jit
def _smoothed_vector_norm_dense_backward(
    vectors,
    upstream,
    gradient,
    rows,
    WIDTH: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    DOUBLE: tl.constexpr,
    VEC_SHAPE: tl.constexpr,
    VEC_STRIDES: tl.constexpr,
    CHANNEL_STRIDE: tl.constexpr,
    UPSTREAM_SHAPE: tl.constexpr,
    UPSTREAM_STRIDES: tl.constexpr,
    NEGATE_VECTORS: tl.constexpr,
    NEGATE_UPSTREAM: tl.constexpr,
    program_start=None,
):
    row = _dense_rows(program_start, BLOCK_ROWS)
    widths = tl.full(row.shape, WIDTH, tl.int64)
    strides = tl.full(row.shape, CHANNEL_STRIDE, tl.int64)
    _store_gradient(
        vectors,
        upstream,
        gradient,
        row_offset(row, UPSTREAM_SHAPE, UPSTREAM_STRIDES),
        row_offset(row, VEC_SHAPE, VEC_STRIDES),
        widths,
        strides,
        row * WIDTH,
        tl.full(row.shape, 1, tl.int64),
        row < rows,
        WIDTH,
        EPS,
        BLOCK_C,
        DOUBLE,
        NEGATE_VECTORS,
        NEGATE_UPSTREAM,
    )


@triton.jit
def _store_gradient(
    vectors,
    upstream,
    gradient,
    row,
    base,
    widths,
    stride,
    gradient_base,
    gradient_stride,
    active,
    loop_width,
    EPS: tl.constexpr,
    BLOCK_C: tl.constexpr,
    DOUBLE: tl.constexpr,
    NEGATE_VECTORS: tl.constexpr = False,
    NEGATE_UPSTREAM: tl.constexpr = False,
):
    channels = tl.arange(0, BLOCK_C)
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    first_mask = active[:, None] & (channels[None, :] < widths[:, None])
    first = tl.load(vectors + base[:, None] + channels[None, :] * stride[:, None], first_mask, 0).to(work)
    square_sum = tl.sum(first * first, 1)
    for start in range(1, tl.cdiv(loop_width, BLOCK_C)):
        index = tl.cast(start, tl.int64) * BLOCK_C + channels
        mask = active[:, None] & (index[None, :] < widths[:, None])
        values = tl.load(vectors + base[:, None] + index[None, :] * stride[:, None], mask, 0).to(work)
        square_sum += tl.sum(values * values, 1)
    norm = libdevice.sqrt(square_sum + tl.full(square_sum.shape, EPS, work))
    cotangent = tl.load(upstream + row, active, 0).to(work)
    if NEGATE_VECTORS ^ NEGATE_UPSTREAM:
        cotangent = -cotangent
    scale = tl.where(norm > 0, cotangent / norm, 0.0)
    tl.store(
        gradient + gradient_base[:, None] + channels[None, :] * gradient_stride[:, None],
        first * scale[:, None],
        first_mask,
    )
    for start in range(1, tl.cdiv(loop_width, BLOCK_C)):
        index = tl.cast(start, tl.int64) * BLOCK_C + channels
        mask = active[:, None] & (index[None, :] < widths[:, None])
        value = tl.load(vectors + base[:, None] + index[None, :] * stride[:, None], mask, 0).to(work)
        tl.store(
            gradient + gradient_base[:, None] + index[None, :] * gradient_stride[:, None],
            value * scale[:, None],
            mask,
        )


@triton.jit
def _ragged_vector_rows(geometry, row, live, samples, static_volume):
    packed_row = row // static_volume
    low = tl.full(row.shape, 0, tl.int64)
    high = tl.where(live, samples, 0).to(tl.int64)
    while tl.sum((low < high).to(tl.int32), axis=0) > 0:
        search = low < high
        center = low + (high - low) // 2
        stop = tl.load(geometry + (center + 1) * 4 + 1, search, 0)
        advance = packed_row >= stop
        low = tl.where(search & advance, center + 1, low)
        high = tl.where(search & ~advance, center, high)
    source_offset = tl.load(geometry + low * 4, live, 0)
    target_offset = tl.load(geometry + low * 4 + 1, live, 0)
    width = tl.load(geometry + low * 4 + 2, live, 0)
    after = tl.load(geometry + low * 4 + 3, live, 1)
    local = packed_row - target_offset
    # The reduced ragged axis may lie between other physically packed axes.
    base = source_offset + (local // after) * width * after + local % after
    return base, width, after


@triton.jit
def _smoothed_vector_norm_ragged(
    vectors,
    output,
    upstream,
    geometry,
    rows,
    samples,
    static_volume,
    EPS: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    DOUBLE: tl.constexpr,
    BACKWARD: tl.constexpr,
    VECTOR_ROW_STRIDE: tl.constexpr,
    VECTOR_TAIL_SHAPE: tl.constexpr,
    VECTOR_TAIL_STRIDES: tl.constexpr,
    UPSTREAM_ROW_STRIDE: tl.constexpr,
    UPSTREAM_TAIL_SHAPE: tl.constexpr,
    UPSTREAM_TAIL_STRIDES: tl.constexpr,
    NEGATE_VECTORS: tl.constexpr,
    NEGATE_UPSTREAM: tl.constexpr,
):
    first = tl.program_id(0).to(tl.int64) * BLOCK_ROWS
    step = tl.num_programs(0).to(tl.int64) * BLOCK_ROWS
    for start in range(first, rows, step):
        row = start + tl.arange(0, BLOCK_ROWS)
        live = row < rows
        packed_base, widths, packed_stride = _ragged_vector_rows(geometry, row, live, samples, static_volume)
        tail_row = row % static_volume
        output_base = packed_base * static_volume + tail_row
        output_stride = packed_stride * static_volume
        if VECTOR_ROW_STRIDE is None:
            base, stride = output_base, output_stride
        else:
            base = packed_base * VECTOR_ROW_STRIDE + row_offset(tail_row, VECTOR_TAIL_SHAPE, VECTOR_TAIL_STRIDES)
            stride = packed_stride * VECTOR_ROW_STRIDE
        width = tl.max(widths, 0)
        if BACKWARD:
            upstream_row = row
            if UPSTREAM_ROW_STRIDE is not None:
                upstream_row = (row // static_volume) * UPSTREAM_ROW_STRIDE + row_offset(
                    tail_row, UPSTREAM_TAIL_SHAPE, UPSTREAM_TAIL_STRIDES
                )
            _store_gradient(
                vectors,
                upstream,
                output,
                upstream_row,
                base,
                widths,
                stride,
                output_base,
                output_stride,
                live,
                width,
                EPS,
                BLOCK_C,
                DOUBLE,
                NEGATE_VECTORS,
                NEGATE_UPSTREAM,
            )
        else:
            _store_norm(
                vectors,
                output,
                row,
                base,
                widths,
                stride,
                live,
                width,
                EPS,
                BLOCK_C,
                DOUBLE,
            )
