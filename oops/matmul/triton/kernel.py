# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

import triton
import triton.language as tl

from oops.core.triton import negate_float_bits, round_tf32


@triton.jit
def _matrix_tile(tile, row_tiles, COLUMN_TILES: tl.constexpr, GROUP_M: tl.constexpr):
    if GROUP_M == 1:
        return tile // COLUMN_TILES, tile % COLUMN_TILES
    # Reuse a weight panel across consecutive rows before streaming the next panel.
    first = tile // (COLUMN_TILES * GROUP_M) * GROUP_M
    count = tl.minimum(GROUP_M, row_tiles - first)
    relative = tile % (COLUMN_TILES * GROUP_M)
    return first + relative % count, relative // count


@triton.jit
def grouped_row_tile(
    offsets_ptr,
    tile,
    GROUPS: tl.constexpr,
    GROUP_BLOCK: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
    offsets_stride=1,
):
    # Reserving one tile per expert makes the rounded offsets strictly increasing,
    # including for empty groups. Boundary tiles beyond the last row do no work.
    index_dtype: tl.constexpr = tl.int64 if GROUPS >= 1 << 31 else tl.int32
    first_block = tl.full((), 0, index_dtype)
    last_block = triton.cdiv(GROUPS, GROUP_BLOCK)
    while first_block + 1 < last_block:
        block = first_block + (last_block - first_block) // 2
        expert = block * GROUP_BLOCK
        start = tl.load(offsets_ptr + expert.to(tl.int64) * offsets_stride).to(tl.int64) // ROW_BLOCK + expert
        first_block = tl.where(tile >= start, block, first_block)
        last_block = tl.where(tile >= start, last_block, block)
    experts = first_block * GROUP_BLOCK + tl.arange(0, GROUP_BLOCK)
    offsets = tl.load(offsets_ptr + experts.to(tl.int64) * offsets_stride, experts < GROUPS, other=0).to(tl.int64)
    rank = offsets // ROW_BLOCK + experts
    group = first_block * GROUP_BLOCK + tl.sum(((tile >= rank) & (experts < GROUPS)).to(tl.int32)) - 1
    first = tl.load(offsets_ptr + group.to(tl.int64) * offsets_stride).to(tl.int64)
    last = tl.load(offsets_ptr + (group.to(tl.int64) + 1) * offsets_stride).to(tl.int64)
    row = first + (tile - (first // ROW_BLOCK + group)) * ROW_BLOCK
    return group, row, last


@triton.jit
def _project_rows(
    input_ptr,
    weight_ptr,
    offsets_ptr,
    output_ptr,
    input_desc,
    weight_desc,
    tail_desc,
    input_row_stride,
    input_channel_stride,
    weight_group_stride,
    weight_output_stride,
    weight_input_stride,
    offsets_stride,
    tile_count,
    GRID_STRIDE: tl.constexpr,
    INPUTS: tl.constexpr,
    OUTPUTS: tl.constexpr,
    GROUPS: tl.constexpr,
    GROUP_BLOCK: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
    OUTPUT_BLOCK: tl.constexpr,
    INPUT_BLOCK: tl.constexpr,
    PRECISION: tl.constexpr,
    USE_TMA: tl.constexpr = False,
    WEIGHT_TRANSPOSED: tl.constexpr = False,
    TAIL_TRANSPOSED: tl.constexpr = False,
    tail_ptr=None,
    tail_group_stride=0,
    tail_output_stride=0,
    tail_input_stride=0,
    PAIRED_WEIGHT: tl.constexpr = False,
    NEGATIVE_INPUT: tl.constexpr = False,
    NEGATIVE_WEIGHT: tl.constexpr = False,
    NEGATIVE_TAIL: tl.constexpr = False,
    INPUT_ROWS_BROADCAST: tl.constexpr = False,
    GROUP_M: tl.constexpr = 1,
):
    tile_dtype: tl.constexpr = tl.int64 if GRID_STRIDE else tl.int32
    first = tl.program_id(0).to(tile_dtype)
    stride = tl.num_programs(0)
    steps = tl.cdiv(tile_count - first, stride) if GRID_STRIDE else 1
    for step in range(steps):
        program = first + tl.cast(step, tile_dtype) * stride
        column_tiles: tl.constexpr = triton.cdiv(OUTPUTS, OUTPUT_BLOCK)
        row_tile, output_tile = _matrix_tile(program, tile_count // column_tiles, column_tiles, GROUP_M)
        group, row, last = grouped_row_tile(
            offsets_ptr, row_tile.to(tl.int64), GROUPS, GROUP_BLOCK, ROW_BLOCK, offsets_stride
        )
        if row < last:
            rows = row + tl.arange(0, ROW_BLOCK)
            columns = output_tile.to(tl.int64) * OUTPUT_BLOCK + tl.arange(0, OUTPUT_BLOCK)
            result = tl.zeros((ROW_BLOCK, OUTPUT_BLOCK), tl.float32)
            if USE_TMA:
                column_i32 = (output_tile * OUTPUT_BLOCK).to(tl.int32)
                row_i32 = row.to(tl.int32)
                if PAIRED_WEIGHT:
                    half_inputs: tl.constexpr = INPUTS // 2
                    half_steps: tl.constexpr = half_inputs // INPUT_BLOCK
                    for reduction in tl.range(0, half_steps, num_stages=3):
                        channel = reduction * INPUT_BLOCK
                        left = input_desc.load([row_i32, channel])
                        if WEIGHT_TRANSPOSED:
                            right = weight_desc.load([group, channel, column_i32]).reshape(INPUT_BLOCK, OUTPUT_BLOCK)
                        else:
                            right = weight_desc.load([group, column_i32, channel]).reshape(OUTPUT_BLOCK, INPUT_BLOCK).T
                        result = tl.dot(left, right, result, input_precision=PRECISION)
                    for reduction in tl.range(0, half_steps, num_stages=3):
                        tail_channel = reduction * INPUT_BLOCK
                        left = input_desc.load([row_i32, half_inputs + tail_channel])
                        if TAIL_TRANSPOSED:
                            right = tail_desc.load([group, tail_channel, column_i32]).reshape(INPUT_BLOCK, OUTPUT_BLOCK)
                        else:
                            right = (
                                tail_desc.load([group, column_i32, tail_channel]).reshape(OUTPUT_BLOCK, INPUT_BLOCK).T
                            )
                        result = tl.dot(left, right, result, input_precision=PRECISION)
                else:
                    for reduction in tl.range(0, triton.cdiv(INPUTS, INPUT_BLOCK), num_stages=3):
                        channel = reduction * INPUT_BLOCK
                        left = input_desc.load([row_i32, channel])
                        if WEIGHT_TRANSPOSED:
                            right = weight_desc.load([group, channel, column_i32]).reshape(INPUT_BLOCK, OUTPUT_BLOCK)
                        else:
                            right = weight_desc.load([group, column_i32, channel]).reshape(OUTPUT_BLOCK, INPUT_BLOCK).T
                        result = tl.dot(left, right, result, input_precision=PRECISION)
            else:
                contraction = tl.arange(0, INPUT_BLOCK)
                for begin in range(triton.cdiv(INPUTS, INPUT_BLOCK)):
                    channels = tl.cast(begin, tl.int64) * INPUT_BLOCK + contraction
                    if INPUT_ROWS_BROADCAST:
                        col_live = channels < INPUTS
                        unique = tl.load(input_ptr + channels * input_channel_stride, col_live, 0.0)
                        if NEGATIVE_INPUT:
                            unique = tl.where(col_live, negate_float_bits(unique), unique)
                        left = tl.where(rows[:, None] < last, unique[None, :], tl.full((), 0.0, unique.dtype))
                    else:
                        left_mask = (rows[:, None] < last) & (channels[None, :] < INPUTS)
                        left = tl.load(
                            input_ptr + rows[:, None] * input_row_stride + channels[None, :] * input_channel_stride,
                            left_mask,
                            other=0.0,
                        )
                        if NEGATIVE_INPUT:
                            left = tl.where(left_mask, negate_float_bits(left), left)
                    address = (
                        weight_ptr
                        + group.to(tl.int64) * weight_group_stride
                        + channels[:, None] * weight_input_stride
                        + columns[None, :] * weight_output_stride
                    )
                    if PAIRED_WEIGHT:
                        half: tl.constexpr = INPUTS // 2
                        in_tail = channels[:, None] >= half
                        tail_address = (
                            tail_ptr
                            + group.to(tl.int64) * tail_group_stride
                            + (channels[:, None] - half) * tail_input_stride
                            + columns[None, :] * tail_output_stride
                        )
                        address = tl.where(in_tail, tail_address, address)
                    right_mask = (channels[:, None] < INPUTS) & (columns[None, :] < OUTPUTS)
                    right = tl.load(address, right_mask, other=0.0)
                    if PAIRED_WEIGHT:
                        if NEGATIVE_WEIGHT and NEGATIVE_TAIL:
                            right = tl.where(right_mask, negate_float_bits(right), right)
                        elif NEGATIVE_WEIGHT:
                            right = tl.where(right_mask & ~in_tail, negate_float_bits(right), right)
                        elif NEGATIVE_TAIL:
                            right = tl.where(right_mask & in_tail, negate_float_bits(right), right)
                    else:
                        if NEGATIVE_WEIGHT:
                            right = tl.where(right_mask, negate_float_bits(right), right)
                    if PRECISION == "tf32":
                        left, right = round_tf32(left), round_tf32(right)
                    result = tl.dot(left, right, result, input_precision=PRECISION)
            tl.store(
                output_ptr + rows[:, None] * OUTPUTS + columns[None, :],
                result.to(output_ptr.dtype.element_ty),
                (rows[:, None] < last) & (columns[None, :] < OUTPUTS),
            )


@triton.jit
def _group_split_counts(
    offsets_ptr,
    total_offset_ptr,
    GROUPS: tl.constexpr,
    GROUP_BLOCK: tl.constexpr,
    SPLIT_ROWS: tl.constexpr,
    SPLIT_CAP: tl.constexpr,
    TARGET_SPLITS: tl.constexpr,
    INT32_OFFSETS: tl.constexpr = False,
    offsets_stride=1,
):
    offset_type: tl.constexpr = tl.int32 if INT32_OFFSETS else tl.int64
    group = tl.arange(0, GROUP_BLOCK)
    first = tl.load(offsets_ptr + group.to(tl.int64) * offsets_stride, group < GROUPS, other=0).to(offset_type)
    last = tl.load(offsets_ptr + (group.to(tl.int64) + 1) * offsets_stride, group < GROUPS, other=0).to(offset_type)
    if total_offset_ptr is None:
        total = tl.load(offsets_ptr + tl.cast(GROUPS, tl.int64) * offsets_stride).to(offset_type)
    else:
        total = tl.load(total_offset_ptr).to(offset_type)
    length = last - first
    if INT32_OFFSETS:
        # Avoid overflowing the numerator of ceil-div near INT32_MAX.
        rows = tl.maximum(SPLIT_ROWS, tl.maximum(total - 1, 0) // TARGET_SPLITS + 1)
        count = tl.maximum(length - 1, 0) // rows + 1
        return tl.where(length > 0, tl.minimum(count, SPLIT_CAP), 0)
    rows = tl.maximum(SPLIT_ROWS, tl.cdiv(total, TARGET_SPLITS))
    return tl.minimum(tl.cdiv(length, rows), SPLIT_CAP).to(tl.int32)


@triton.jit
def _store_weight_gradient(
    result,
    output_ptr,
    up_ptr,
    group,
    column,
    channel,
    INPUTS: tl.constexpr,
    OUTPUTS: tl.constexpr,
    ACCUMULATE: tl.constexpr,
    PAIRED: tl.constexpr,
    PHYSICAL_BANK_WIDTH: tl.constexpr = 0,
    LOGICAL_BANK_WIDTH: tl.constexpr = 0,
    LOGICAL_INPUTS: tl.constexpr = 0,
):
    active = (column < OUTPUTS) & (channel < INPUTS)
    if PHYSICAL_BANK_WIDTH:
        bank, bank_column = column // PHYSICAL_BANK_WIDTH, column % PHYSICAL_BANK_WIDTH
        logical_outputs: tl.constexpr = OUTPUTS // PHYSICAL_BANK_WIDTH * LOGICAL_BANK_WIDTH
        logical_column = bank * LOGICAL_BANK_WIDTH + bank_column
        address = (group.to(tl.int64) * logical_outputs + logical_column) * LOGICAL_INPUTS + channel
        active &= (bank_column < LOGICAL_BANK_WIDTH) & (channel < LOGICAL_INPUTS)
    elif PAIRED:
        hidden: tl.constexpr = OUTPUTS // 2
        gate = column < hidden
        output_ptr = tl.where(gate, output_ptr, up_ptr)
        address = (group.to(tl.int64) * hidden + tl.where(gate, column, column - hidden)) * INPUTS + channel
    else:
        address = (group.to(tl.int64) * OUTPUTS + column) * INPUTS + channel
    if ACCUMULATE:
        result += tl.load(output_ptr + address, active, other=0.0)
    tl.store(output_ptr + address, result, active)


@triton.jit
def _weight_boundary(
    result,
    positions_ptr,
    previous_ptr,
    following_ptr,
    group,
    column,
    channel,
    rows,
    INPUTS: tl.constexpr,
    OUTPUTS: tl.constexpr,
):
    first = tl.load(positions_ptr + group).to(tl.int64)
    last = tl.load(positions_ptr + group + 1).to(tl.int64)
    address = column * INPUTS + channel
    live = (column < OUTPUTS) & (channel < INPUTS)
    if (first < 0) & (last > 0):
        result += tl.load(previous_ptr + address, live, 0.0)
    if (first < rows) & (last > rows):
        tl.store(following_ptr + address, result, live)
    # Only globally empty experts need a zero from the first window. Future
    # nonempty experts write their own tiles once their last row is reached.
    pending = (last > rows) & (first < last)
    return result, pending


@triton.jit
def _tma_gradient(desc, result, group, column, channel, ACCUMULATE: tl.constexpr):
    if ACCUMULATE:
        previous = desc.load([group, column, channel]).reshape(result.shape)
        result += previous
    desc.store([group, column, channel], result.to(desc.dtype)[None, :, :])


@triton.jit(do_not_specialize=["tile_begin", "partial_row_stride"])
def _weight_partials(
    upstream_ptr,
    input_ptr,
    offsets_ptr,
    total_offset_ptr,
    partial_ptr,
    output_ptr,
    tile_begin,
    partial_row_stride,
    upstream_row_stride,
    upstream_channel_stride,
    input_row_stride,
    input_channel_stride,
    offsets_stride,
    upstream_desc,
    input_desc,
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
    PRECISION: tl.constexpr,
    USE_TMA: tl.constexpr,
    STORE_SINGLE_SPLIT: tl.constexpr,
    ACCUMULATE: tl.constexpr,
    up_ptr=None,
    grad_desc=None,
    up_grad_desc=None,
    PAIRED: tl.constexpr = False,
    NEGATIVE_PRODUCT: tl.constexpr = False,
    GROUP_M: tl.constexpr = 1,
    positions_ptr=None,
    previous_ptr=None,
    following_ptr=None,
    window_rows=0,
):
    partial_row = tl.program_id(1)
    local_tile = tl.program_id(0)
    if partial_ptr is None:
        group, split, splits = partial_row, tl.full((), 0, tl.int32), 1
    else:
        counts = _group_split_counts(
            offsets_ptr,
            total_offset_ptr,
            GROUPS,
            GROUP_BLOCK,
            SPLIT_ROWS,
            SPLIT_CAP,
            TARGET_SPLITS,
            False,
            offsets_stride,
        )
        experts = tl.arange(0, GROUP_BLOCK)
        if STORE_SINGLE_SPLIT and not ACCUMULATE:
            # An empty expert owns one output tile without taking a scratch slot.
            counts = tl.where(experts < GROUPS, tl.maximum(counts, 1), 0)
        cumulative = tl.cumsum(counts)
        if partial_row >= tl.sum(counts):
            return
        group = tl.sum(((partial_row >= cumulative) & (experts < GROUPS)).to(tl.int32))
        preceding = tl.sum(tl.where(experts < group, counts, 0))
        splits = tl.sum(tl.where(experts == group, counts, 0))
        split = partial_row - preceding
    tile = tile_begin.to(tl.int64) + local_tile.to(tl.int64)
    input_tiles: tl.constexpr = triton.cdiv(INPUTS, INPUT_BLOCK)
    output_tile, input_tile = _matrix_tile(tile, triton.cdiv(OUTPUTS, OUTPUT_BLOCK), input_tiles, GROUP_M)
    columns = output_tile * OUTPUT_BLOCK + tl.arange(0, OUTPUT_BLOCK)
    channels = input_tile * INPUT_BLOCK + tl.arange(0, INPUT_BLOCK)
    first = tl.load(offsets_ptr + group.to(tl.int64) * offsets_stride).to(tl.int64)
    last = tl.load(offsets_ptr + (group.to(tl.int64) + 1) * offsets_stride).to(tl.int64)
    if ACCUMULATE and partial_ptr is None:
        if first == last:
            return
    result = tl.zeros((OUTPUT_BLOCK, INPUT_BLOCK), tl.float32)
    if USE_TMA:
        begin = first + split.to(tl.int64) * REDUCTION_BLOCK
        stride = splits * REDUCTION_BLOCK
        complete = tl.maximum(last - begin + stride - REDUCTION_BLOCK, 0) // stride
        output_col = (output_tile * OUTPUT_BLOCK).to(tl.int32)
        input_col = (input_tile * INPUT_BLOCK).to(tl.int32)
        for step in tl.range(complete):
            row = (begin + step * stride).to(tl.int32)
            upstream = upstream_desc.load([row, output_col])
            values = input_desc.load([row, input_col])
            result = tl.dot(upstream.T, values, result, input_precision=PRECISION)
        tail = begin + complete * stride
        if tail < last:
            upstream = upstream_desc.load([tail.to(tl.int32), output_col])
            values = input_desc.load([tail.to(tl.int32), input_col])
            # A descriptor can load neighboring experts past this expert's last row.
            active = tail + tl.arange(0, REDUCTION_BLOCK) < last
            upstream = tl.where(active[:, None], upstream, 0.0)
            values = tl.where(active[:, None], values, 0.0)
            result = tl.dot(upstream.T, values, result, input_precision=PRECISION)
    else:
        steps = tl.cdiv(last - first, splits * REDUCTION_BLOCK)
        for step in range(steps):
            begin = first + (step * splits + split).to(tl.int64) * REDUCTION_BLOCK
            rows = begin + tl.arange(0, REDUCTION_BLOCK)
            upstream_mask = (rows[None, :] < last) & (columns[:, None] < OUTPUTS)
            input_mask = (rows[:, None] < last) & (channels[None, :] < INPUTS)
            upstream = tl.load(
                upstream_ptr + rows[None, :] * upstream_row_stride + columns[:, None] * upstream_channel_stride,
                upstream_mask,
                other=0.0,
            )
            values = tl.load(
                input_ptr + rows[:, None] * input_row_stride + channels[None, :] * input_channel_stride,
                input_mask,
                other=0.0,
            )
            if PRECISION == "tf32":
                upstream, values = round_tf32(upstream), round_tf32(values)
            result = tl.dot(upstream, values, result, input_precision=PRECISION)
    if NEGATIVE_PRODUCT:
        result = tl.where(result == 0.0, result, negate_float_bits(result))
    if STORE_SINGLE_SPLIT:
        if splits == 1:
            # This CTA owns the entire output tile for the expert.
            if positions_ptr is not None:
                result, pending = _weight_boundary(
                    result,
                    positions_ptr,
                    previous_ptr,
                    following_ptr,
                    group,
                    columns[:, None],
                    channels[None, :],
                    window_rows,
                    INPUTS,
                    OUTPUTS,
                )
                if pending:
                    return
            if grad_desc is not None:
                col = (output_tile * OUTPUT_BLOCK).to(tl.int32)
                key = (input_tile * INPUT_BLOCK).to(tl.int32)
                if PAIRED:
                    if col < OUTPUTS // 2:
                        _tma_gradient(grad_desc, result, group, col, key, ACCUMULATE)
                    else:
                        _tma_gradient(up_grad_desc, result, group, col - OUTPUTS // 2, key, ACCUMULATE)
                else:
                    _tma_gradient(grad_desc, result, group, col, key, ACCUMULATE)
                return
            # If the gate/up boundary is tile aligned the entire CTA shares one base pointer.
            whole_bank: tl.constexpr = PAIRED and OUTPUTS % (2 * OUTPUT_BLOCK) == 0
            if whole_bank:
                hidden: tl.constexpr = OUTPUTS // 2
                second = output_tile >= hidden // OUTPUT_BLOCK
                output_ptr = tl.where(second, up_ptr, output_ptr)
                columns = columns - tl.where(second, hidden, 0)
            _store_weight_gradient(
                result,
                output_ptr,
                up_ptr,
                group,
                columns[:, None],
                channels[None, :],
                INPUTS,
                OUTPUTS // 2 if whole_bank else OUTPUTS,
                ACCUMULATE and positions_ptr is None,
                PAIRED and not whole_bank,
            )
            return
    if partial_ptr is not None:
        if STORE_SINGLE_SPLIT:
            preceding = tl.sum(tl.where((experts < group) & (counts > 1), counts, 0))
            partial_row = preceding + split
        address = (
            partial_row.to(tl.int64) * partial_row_stride
            + local_tile.to(tl.int64) * OUTPUT_BLOCK * INPUT_BLOCK
            + tl.arange(0, OUTPUT_BLOCK)[:, None] * INPUT_BLOCK
            + tl.arange(0, INPUT_BLOCK)[None, :]
        )
        tl.store(partial_ptr + address, result)


@triton.jit(do_not_specialize=["tile_begin", "partial_row_stride"])
def _finish_weight_gradient(
    partial_ptr,
    offsets_ptr,
    total_offset_ptr,
    output_ptr,
    tile_begin,
    partial_row_stride,
    INPUTS: tl.constexpr,
    OUTPUTS: tl.constexpr,
    GROUPS: tl.constexpr,
    GROUP_BLOCK: tl.constexpr,
    SPLIT_CAP: tl.constexpr,
    SPLIT_ROWS: tl.constexpr,
    TARGET_SPLITS: tl.constexpr,
    OUTPUT_BLOCK: tl.constexpr,
    INPUT_BLOCK: tl.constexpr,
    STORE_SINGLE_SPLIT: tl.constexpr,
    ELEMENT_BLOCK: tl.constexpr,
    ACCUMULATE: tl.constexpr,
    ZERO_EMPTY: tl.constexpr = False,
    INT32_OFFSETS: tl.constexpr = False,
    offsets_stride=1,
    up_ptr=None,
    PAIRED: tl.constexpr = False,
    expert_ids_ptr=None,
    PHYSICAL_BANK_WIDTH: tl.constexpr = 0,
    LOGICAL_BANK_WIDTH: tl.constexpr = 0,
    LOGICAL_INPUTS: tl.constexpr = 0,
    positions_ptr=None,
    previous_ptr=None,
    following_ptr=None,
    window_rows=0,
):
    rank = tl.program_id(0)
    if not STORE_SINGLE_SPLIT and not ZERO_EMPTY:
        first = tl.load(offsets_ptr + rank.to(tl.int64) * offsets_stride).to(tl.int64)
        last = tl.load(offsets_ptr + (rank.to(tl.int64) + 1) * offsets_stride).to(tl.int64)
        if first == last:
            return
    counts = _group_split_counts(
        offsets_ptr,
        total_offset_ptr,
        GROUPS,
        GROUP_BLOCK,
        SPLIT_ROWS,
        SPLIT_CAP,
        TARGET_SPLITS,
        INT32_OFFSETS,
        offsets_stride,
    )
    experts = tl.arange(0, GROUP_BLOCK)
    if STORE_SINGLE_SPLIT:
        multiple = (counts > 1).to(tl.int32)
        cumulative = tl.cumsum(multiple)
        if rank >= tl.sum(multiple):
            return
        group = tl.sum(((rank >= cumulative) & (experts < GROUPS)).to(tl.int32))
        scratch_counts = tl.where(counts > 1, counts, 0)
    else:
        group = rank
        scratch_counts = counts
    preceding = tl.sum(tl.where(experts < group, scratch_counts, 0))
    splits = tl.sum(tl.where(experts == group, counts, 0))
    local_tile = tl.program_id(1).to(tl.int64)
    tile_area: tl.constexpr = OUTPUT_BLOCK * INPUT_BLOCK
    entry = tl.arange(0, ELEMENT_BLOCK)
    if ELEMENT_BLOCK < tile_area:
        entry += tl.program_id(2) * ELEMENT_BLOCK
    tile = tile_begin.to(tl.int64) + local_tile
    input_tiles: tl.constexpr = triton.cdiv(INPUTS, INPUT_BLOCK)
    column = tile // input_tiles * OUTPUT_BLOCK + entry // INPUT_BLOCK
    channel = tile % input_tiles * INPUT_BLOCK + entry % INPUT_BLOCK
    result = tl.full((ELEMENT_BLOCK,), 0, tl.float32)
    for split in range(splits):
        result += tl.load(
            partial_ptr + (preceding.to(tl.int64) + split) * partial_row_stride + local_tile * tile_area + entry,
        )
    if positions_ptr is not None:
        result, pending = _weight_boundary(
            result, positions_ptr, previous_ptr, following_ptr, group, column, channel, window_rows, INPUTS, OUTPUTS
        )
        if pending:
            return
    if expert_ids_ptr is None:
        expert = group
    else:
        expert = tl.load(expert_ids_ptr + group).to(tl.int64)
    _store_weight_gradient(
        result,
        output_ptr,
        up_ptr,
        expert,
        column,
        channel,
        INPUTS,
        OUTPUTS,
        ACCUMULATE and positions_ptr is None,
        PAIRED,
        PHYSICAL_BANK_WIDTH,
        LOGICAL_BANK_WIDTH,
        LOGICAL_INPUTS,
    )
