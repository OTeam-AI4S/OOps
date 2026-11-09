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

from oops.core.triton import feature_tile_id, maximum_nan, tile_loop_bound
from oops.matmul.triton.fp8_encoding import encode_fp8, fp8_scale


@triton.jit(do_not_specialize=["experts"])
def _align_groups(ends, sizes, starts, experts, GROUP_BLOCK: tl.constexpr, ALIGN: tl.constexpr):
    lanes = tl.arange(0, GROUP_BLOCK).to(tl.int64)
    carry = tl.full((), 0, starts.dtype.element_ty)
    for base in range(0, experts, GROUP_BLOCK):
        expert = tl.cast(base, tl.int64) + lanes
        active = expert < experts
        begin = tl.load(ends + expert - 1, (expert > 0) & active, other=0)
        end = tl.load(ends + expert, active, other=0)
        size = tl.where(active, tl.cdiv(end - begin, ALIGN) * ALIGN, 0)
        tl.store(sizes + expert, size, active)
        tl.store(starts + expert, carry + tl.cumsum(size, 0) - size, active)
        carry += tl.sum(size, 0)
    tl.store(starts + experts, carry)


@triton.jit
def _build_tile_table(
    ends,
    starts,
    sizes,
    tiles,
    tile_count,
    EXPERTS: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    ALIGN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tile = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    lower = tl.full((BLOCK,), 0, tl.int32)
    upper = tl.full((BLOCK,), EXPERTS - 1, tl.int32)
    # Find the first aligned expert end after the tile start.
    for _ in tl.static_range(SEARCH_STEPS):
        middle = lower + (upper - lower) // 2
        aligned_end = tl.load(starts + middle + 1)
        after = (lower < upper) & (tile * ALIGN >= aligned_end)
        lower = tl.where(after, middle + 1, lower)
        upper = tl.where(after, upper, middle)
    expert = lower
    aligned_start = tl.load(starts + expert)
    aligned_size = tl.load(sizes + expert)
    source_start = tl.load(ends + expert - 1, expert > 0, other=0)
    source_end = tl.load(ends + expert)
    active = tile < tile_count
    tl.store(tiles + tile, aligned_start, active)
    tl.store(tiles + tile_count + tile, aligned_size, active)
    tl.store(tiles + 2 * tile_count + tile, source_start, active)
    tl.store(tiles + 3 * tile_count + tile, source_end - source_start, active)
    tl.store(tiles + 4 * tile_count + tile, expert, active)


@triton.jit(do_not_specialize=["assignments"])
def _align_inverse(
    indices,
    inverse,
    starts,
    offsets,
    assignments,
    TOP_K: tl.constexpr,
    TOKEN_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    active = index < assignments
    expert = tl.load(indices + index // TOP_K * TOKEN_STRIDE + index % TOP_K * SLOT_STRIDE, active, other=0)
    row = tl.load(inverse + index, active, other=0)
    aligned_start = tl.load(starts + expert, active, other=0)
    source_start = tl.load(offsets + expert, active, other=0)
    tl.store(inverse + index, row + (aligned_start - source_start), active)


@triton.jit(do_not_specialize=["tokens", "route_scale"])
def _cotangent_amax(
    upstream_ptr,
    weights,
    partials,
    row_scale,
    tokens,
    route_scale,
    TOP_K: tl.constexpr,
    CHANNELS: tl.constexpr,
    LOGICAL_CHANNELS: tl.constexpr,
    UPSTREAM_ROW_STRIDE: tl.constexpr,
    UPSTREAM_COLUMN_STRIDE: tl.constexpr,
    WEIGHT_ROW_STRIDE: tl.constexpr,
    WEIGHT_COLUMN_STRIDE: tl.constexpr,
    PREPARED: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
    BLOCK_SLOTS: tl.constexpr,
    ADJOINT: tl.constexpr,
    WEIGHTED: tl.constexpr,
    MAX_VALUE: tl.constexpr,
    TINY: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    column = tl.arange(0, BLOCK_COLUMNS).to(tl.int64)
    slot = tl.arange(0, BLOCK_SLOTS).to(tl.int64)
    active = row < tokens
    upstream = tl.load(
        upstream_ptr + row[:, None] * UPSTREAM_ROW_STRIDE + column[None, :] * UPSTREAM_COLUMN_STRIDE,
        active[:, None] & (column[None, :] < LOGICAL_CHANNELS),
        other=0,
    ).to(tl.float32)
    if WEIGHTED:
        route = tl.load(
            weights + row[:, None] * WEIGHT_ROW_STRIDE + slot[None, :] * WEIGHT_COLUMN_STRIDE,
            active[:, None] & (slot[None, :] < TOP_K),
            other=0,
        ).to(tl.float32)
        route_max = tl.reduce(tl.abs(route), 1, maximum_nan)
        for start in tl.range(BLOCK_SLOTS, tile_loop_bound(TOP_K, BLOCK_SLOTS), BLOCK_SLOTS):
            columns = start + slot
            route = tl.load(
                weights + row[:, None] * WEIGHT_ROW_STRIDE + columns[None, :] * WEIGHT_COLUMN_STRIDE,
                active[:, None] & (columns[None, :] < TOP_K),
                other=0,
            ).to(tl.float32)
            route_max = maximum_nan(route_max, tl.reduce(tl.abs(route), 1, maximum_nan))
        upstream_max = tl.reduce(tl.abs(upstream * route_scale), 1, maximum_nan)
    if ADJOINT:
        unweighted = tl.reduce(tl.abs(upstream), 1, maximum_nan)
    if CHANNELS > BLOCK_COLUMNS:
        for start in tl.range(BLOCK_COLUMNS, CHANNELS, BLOCK_COLUMNS):
            columns = start + column
            block = tl.load(
                upstream_ptr + row[:, None] * UPSTREAM_ROW_STRIDE + columns[None, :] * UPSTREAM_COLUMN_STRIDE,
                active[:, None] & (columns[None, :] < LOGICAL_CHANNELS),
                other=0,
            ).to(tl.float32)
            if WEIGHTED:
                block_max = tl.reduce(tl.abs(block * route_scale), 1, maximum_nan)
                upstream_max = maximum_nan(upstream_max, block_max)
            if ADJOINT:
                unweighted = maximum_nan(unweighted, tl.reduce(tl.abs(block), 1, maximum_nan))
    if WEIGHTED:
        # Magnitude selection commutes with the prepared half-precision rounding.
        weighted = (upstream_max * route_max).to(PREPARED).to(tl.float32)
        tl.store(partials + tl.program_id(0), tl.reduce(tl.where(active, weighted, 0.0), 0, maximum_nan))
    if ADJOINT:
        tl.store(row_scale + row, fp8_scale(unweighted, MAX_VALUE, TINY), active)


@triton.jit
def _cotangent_scale(
    partials,
    scalar,
    PARTS: tl.constexpr,
    BLOCK: tl.constexpr,
    MAX_VALUE: tl.constexpr,
    TINY: tl.constexpr,
):
    part = tl.arange(0, BLOCK)
    maxima = tl.load(partials + part, part < PARTS, other=0)
    if PARTS > BLOCK:
        for start in tl.range(BLOCK, PARTS, BLOCK):
            index = start + part
            maxima = maximum_nan(maxima, tl.load(partials + index, index < PARTS, other=0))
    scale = fp8_scale(tl.reduce(maxima, 0, maximum_nan), MAX_VALUE, TINY)
    tl.store(scalar, scale)


@triton.jit(do_not_specialize=["route_scale"])
def _pack_routes(
    values,
    weights,
    order,
    tiles,
    scale,
    row_scale,
    rowwise,
    columnwise,
    route_scale,
    TILE_COUNT: tl.constexpr,
    TOP_K: tl.constexpr,
    CHANNELS: tl.constexpr,
    VALUE_CHANNELS: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    COLUMN_STRIDE: tl.constexpr,
    WEIGHT_ROW_STRIDE: tl.constexpr,
    WEIGHT_COLUMN_STRIDE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
    ALIGN: tl.constexpr,
    MAX_VALUE: tl.constexpr,
    STORAGE: tl.constexpr,
    PREPARED: tl.constexpr,
    GRADIENT: tl.constexpr,
    SAVE_ROW: tl.constexpr,
    SAVE_COLUMN: tl.constexpr,
    ADJOINT: tl.constexpr,
    PAGED_COLUMNS: tl.constexpr,
):
    block = tl.program_id(0).to(tl.int64)
    column_tile = tl.program_id(1).to(tl.int64)
    if PAGED_COLUMNS:
        column_tile = feature_tile_id()
        if column_tile >= tl.cdiv(CHANNELS, BLOCK_COLUMNS):
            return
    tile = block // (ALIGN // BLOCK_ROWS)
    aligned_start = tl.load(tiles + tile).to(tl.int64)
    source_start = tl.load(tiles + 2 * TILE_COUNT + tile).to(tl.int64)
    source_length = tl.load(tiles + 3 * TILE_COUNT + tile).to(tl.int64)
    row = block * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    local_row = row - aligned_start
    column = column_tile * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
    active = local_row < source_length
    assignment = tl.load(order + source_start + local_row, active, other=0)
    token = (assignment // TOP_K).to(tl.int64)
    value = tl.load(
        values + token[:, None] * ROW_STRIDE + column[None, :] * COLUMN_STRIDE,
        active[:, None] & (column[None, :] < VALUE_CHANNELS),
        other=0.0,
        eviction_policy="evict_last",
    )
    if GRADIENT and (SAVE_COLUMN or not ADJOINT):
        weight = tl.load(
            weights + token * WEIGHT_ROW_STRIDE + (assignment % TOP_K).to(tl.int64) * WEIGHT_COLUMN_STRIDE,
            active,
            other=0.0,
        ).to(tl.float32)
        weighted = ((value.to(tl.float32) * route_scale) * weight[:, None]).to(PREPARED)
        packed = encode_fp8(weighted, tl.load(scale), MAX_VALUE).to(STORAGE)
    else:
        packed = value
    if SAVE_ROW:
        if ADJOINT:
            scales = tl.load(row_scale + token, active, other=1.0)
            encoded_row = encode_fp8(value, scales[:, None], MAX_VALUE).to(STORAGE)
        else:
            encoded_row = packed
        tl.store(
            rowwise + row[:, None] * CHANNELS + column[None, :],
            encoded_row,
            column[None, :] < CHANNELS,
            cache_modifier=".cs",
        )
    if SAVE_COLUMN:
        tl.store(
            columnwise + (tile * CHANNELS + column[:, None]) * ALIGN + (row % ALIGN)[None, :],
            packed.T,
            column[:, None] < CHANNELS,
            cache_modifier=".cs",
        )
