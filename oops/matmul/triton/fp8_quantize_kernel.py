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

import triton
import triton.language as tl

from oops.core.triton import feature_tile_id, maximum_nan, negate_float_bits

from .fp8_encoding import encode_fp8, fp8_scale


@triton.jit(do_not_specialize=["rows"])
def _row_amax(
    input_ptr,
    partial_ptr,
    rows,
    COLUMNS: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    COLUMN_STRIDE: tl.constexpr,
    PREPARED: tl.constexpr,
    PARTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tile = tl.program_id(0)
    total = rows.to(tl.int64) * COLUMNS
    lanes = tl.arange(0, BLOCK)
    magnitude = tl.full((BLOCK,), 0.0, tl.float32)
    for step in range(tile, tl.cdiv(total, BLOCK), PARTS):
        index = tl.cast(step, tl.int64) * BLOCK + lanes
        active = index < total
        if ROW_STRIDE == COLUMNS and COLUMN_STRIDE == 1:
            values = tl.load(input_ptr + index, active, other=0.0).to(PREPARED)
        else:
            row = index // COLUMNS
            column = index % COLUMNS
            values = tl.load(input_ptr + row * ROW_STRIDE + column * COLUMN_STRIDE, active, other=0.0).to(PREPARED)
        magnitude = maximum_nan(magnitude, tl.abs(values.to(tl.float32)))
    tl.store(partial_ptr + tile, tl.reduce(magnitude, 0, maximum_nan))


@triton.jit
def _quantize_fp8(
    input_ptr,
    partials_ptr,
    scale_ptr,
    output_ptr,
    size,
    COLUMNS: tl.constexpr,
    STORAGE_COLUMNS: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    COLUMN_STRIDE: tl.constexpr,
    PREPARED: tl.constexpr,
    MAX_VALUE: tl.constexpr,
    TINY: tl.constexpr,
    BLOCK: tl.constexpr,
    PARTS: tl.constexpr,
    PARTIAL_BLOCK: tl.constexpr,
    USE_SAVED_SCALE: tl.constexpr = False,
    NEGATIVE_INPUT: tl.constexpr = False,
    program_start=None,
):
    tile = tl.program_id(0)
    if program_start is not None:
        tile = tile.to(tl.int64) + tl.cast(program_start, tl.int64)
    index = tile.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    active = index < size
    if ROW_STRIDE == COLUMNS and COLUMN_STRIDE == 1 and STORAGE_COLUMNS == COLUMNS:
        valid = active
        values = tl.load(input_ptr + index, valid, other=0).to(PREPARED)
    else:
        column = index % STORAGE_COLUMNS
        valid = active & (column < COLUMNS)
        source = index // STORAGE_COLUMNS * ROW_STRIDE + column * COLUMN_STRIDE
        values = tl.load(input_ptr + source, valid, other=0).to(PREPARED)
    if NEGATIVE_INPUT:
        values = tl.where(valid, negate_float_bits(values), values)
    if USE_SAVED_SCALE:
        scale = tl.load(scale_ptr)
    else:
        part_idx = tl.arange(0, PARTIAL_BLOCK)
        maxima = tl.load(partials_ptr + part_idx, part_idx < PARTS, other=0.0)
        magnitude = tl.reduce(maxima, 0, maximum_nan)
        scale = fp8_scale(magnitude, MAX_VALUE, TINY)
    packed = encode_fp8(values, scale, MAX_VALUE).to(output_ptr.dtype.element_ty)
    tl.store(output_ptr + index, packed, active)
    if not USE_SAVED_SCALE:
        if tile == 0:
            tl.store(scale_ptr, scale)


@triton.jit
def _expert_bank(EXPERTS: tl.constexpr, PAGED_EXPERTS: tl.constexpr):
    if PAGED_EXPERTS:
        index = feature_tile_id()
        return index % EXPERTS, (index // EXPERTS).to(tl.int32)
    return tl.program_id(1).to(tl.int64), tl.program_id(2)


@triton.jit
def _weight_amax(
    first_ptr,
    second_ptr,
    partial_ptr,
    G0: tl.constexpr,
    G1: tl.constexpr,
    G2: tl.constexpr,
    U0: tl.constexpr,
    U1: tl.constexpr,
    U2: tl.constexpr,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    BANKS: tl.constexpr,
    PARTS: tl.constexpr,
    CAST: tl.constexpr,
    BLOCK: tl.constexpr,
    EXPERTS: tl.constexpr,
    PAGED_EXPERTS: tl.constexpr,
):
    tile = tl.program_id(0)
    expert, bank = _expert_bank(EXPERTS, PAGED_EXPERTS)
    if PAGED_EXPERTS:
        if bank >= BANKS:
            return
    lanes = tl.arange(0, BLOCK)
    magnitude = tl.full((BLOCK,), 0, tl.float32)
    for step in range(tile, tl.cdiv(ROWS * WIDTH, BLOCK), PARTS):
        index = step.to(tl.int64) * BLOCK + lanes  # type: ignore[attr-defined]
        use_second = False
        if BANKS == 2:
            use_second = bank == 1
        if use_second:
            values = tl.load(
                second_ptr + expert * U0 + index // WIDTH * U1 + index % WIDTH * U2, index < ROWS * WIDTH, other=0
            ).to(CAST)
        else:
            values = tl.load(
                first_ptr + expert * G0 + index // WIDTH * G1 + index % WIDTH * G2, index < ROWS * WIDTH, other=0
            ).to(CAST)
        magnitude = maximum_nan(magnitude, tl.abs(values.to(tl.float32)))
    tl.store(partial_ptr + (expert * BANKS + bank) * PARTS + tile, tl.reduce(magnitude, 0, maximum_nan))


@triton.jit
def _expert_scales(
    partial_ptr,
    scale_ptr,
    PARTS: tl.constexpr,
    BLOCK: tl.constexpr,
    MAX_VALUE: tl.constexpr,
    TINY: tl.constexpr,
):
    expert = tl.program_id(0).to(tl.int64)
    index = tl.arange(0, BLOCK)
    maxima = tl.load(partial_ptr + expert * PARTS + index, index < PARTS, other=0.0)
    magnitude = tl.reduce(maxima, 0, maximum_nan)
    tl.store(scale_ptr + expert, fp8_scale(magnitude, MAX_VALUE, TINY))


@triton.jit
def _weight_encode(
    first_ptr,
    second_ptr,
    scale_ptr,
    row_ptr,
    column_ptr,
    G0: tl.constexpr,
    G1: tl.constexpr,
    G2: tl.constexpr,
    U0: tl.constexpr,
    U1: tl.constexpr,
    U2: tl.constexpr,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    STORAGE_ROWS: tl.constexpr,
    STORAGE_WIDTH: tl.constexpr,
    BANKS: tl.constexpr,
    CAST: tl.constexpr,
    MAX_VALUE: tl.constexpr,
    SAVE_ROW: tl.constexpr,
    SAVE_COLUMN: tl.constexpr,
    BLOCK: tl.constexpr,
    EXPERTS: tl.constexpr,
    PAGED_EXPERTS: tl.constexpr,
    NEGATIVE_FIRST: tl.constexpr = False,
    NEGATIVE_SECOND: tl.constexpr = False,
    program_start=None,
):
    tile = tl.program_id(0)
    if program_start is not None:
        tile = tile.to(tl.int64) + tl.cast(program_start, tl.int64)
    expert, bank = _expert_bank(EXPERTS, PAGED_EXPERTS)
    if PAGED_EXPERTS:
        if bank >= BANKS:
            return
    index = tile.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    storage = index < STORAGE_ROWS * STORAGE_WIDTH
    row = index // STORAGE_WIDTH
    column = index % STORAGE_WIDTH
    active = storage & (row < ROWS) & (column < WIDTH)
    use_second = False
    if BANKS == 2:
        use_second = bank == 1
    if use_second:
        values = tl.load(second_ptr + expert * U0 + row * U1 + column * U2, active, other=0.0).to(CAST)
        if NEGATIVE_SECOND:
            values = tl.where(active, negate_float_bits(values), values)
    else:
        values = tl.load(first_ptr + expert * G0 + row * G1 + column * G2, active, other=0.0).to(CAST)
        if NEGATIVE_FIRST:
            values = tl.where(active, negate_float_bits(values), values)
    packed = encode_fp8(values, tl.load(scale_ptr + expert), MAX_VALUE).to(row_ptr.dtype.element_ty)
    base = expert * BANKS * STORAGE_ROWS * STORAGE_WIDTH
    packed_row = bank * STORAGE_ROWS + row
    if SAVE_ROW:
        tl.store(row_ptr + base + packed_row * STORAGE_WIDTH + column, packed, storage)
    if SAVE_COLUMN:
        tl.store(column_ptr + base + column * (BANKS * STORAGE_ROWS) + packed_row, packed, storage)
