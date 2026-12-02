# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import triton
import triton.language as tl

from oops.core.triton import negate_float_bits, paged_program_id, row_offset


@triton.jit
def _length(pointer, batch_index, batch_shape, strides, limit):
    length = tl.load(pointer + row_offset(batch_index, batch_shape, strides))
    return tl.minimum(tl.maximum(length.to(tl.int64), 0), limit)


@triton.jit(
    do_not_specialize=(
        "predicted_size",
        "reference_size",
        "words_per_row",
        "edge_stride",
        "programs_per_batch",
        "batch_start",
        "gap_float32_bits",
        "gap_float64_low",
        "gap_float64_high",
    )
)
def _fill_routes(
    similarity,
    predicted_length,
    reference_length,
    routes,
    edge_scores,
    progress,
    predicted_size,
    reference_size,
    words_per_row,
    edge_stride,
    programs_per_batch,
    batch_start,
    gap_float32_bits,
    gap_float64_low,
    gap_float64_high,
    batch_shape,
    length_strides,
    similarity_strides,
    DOUBLE: tl.constexpr,
    NEGATE_SIMILARITY: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
    program_start=None,
):
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    program = paged_program_id(program_start)
    programs_per_sample = tl.cast(programs_per_batch, tl.int64)
    local_batch = program // programs_per_sample
    worker = (program % programs_per_sample).to(tl.int32)
    workers = programs_per_sample.to(tl.int32)
    batch_index = local_batch + tl.cast(batch_start, tl.int64)

    predicted_limit = tl.cast(predicted_size, tl.int64)
    reference_limit = tl.cast(reference_size, tl.int64)
    predicted_count = _length(predicted_length, batch_index, batch_shape, length_strides[0], predicted_limit).to(
        tl.int32
    )
    reference_count = _length(reference_length, batch_index, batch_shape, length_strides[1], reference_limit).to(
        tl.int32
    )

    active_strips = (predicted_count + BLOCK_ROWS - 1) // BLOCK_ROWS
    if (reference_count <= 0) | (worker >= active_strips):
        return

    interior_gap = tl.cast(gap_float32_bits, tl.int32).to(tl.float32, bitcast=True).to(work)
    if DOUBLE:
        low_bits = tl.cast(gap_float64_low, tl.uint32).to(tl.uint64)
        high_bits = tl.cast(gap_float64_high, tl.uint32).to(tl.uint64)
        boundary_gap = (low_bits | (high_bits << 32)).to(tl.float64, bitcast=True)
    else:
        boundary_gap = interior_gap

    row = tl.arange(0, BLOCK_ROWS)
    above = tl.maximum(row - 1, 0)
    last_row_lane = tl.full((BLOCK_ROWS,), BLOCK_ROWS - 1, tl.int32)
    negative_infinity = tl.full((BLOCK_ROWS,), -float("inf"), work)

    batch_similarity_base = row_offset(batch_index, batch_shape, similarity_strides)
    similarity_row_stride = tl.cast(similarity_strides[-2], tl.int64)
    similarity_column_stride = tl.cast(similarity_strides[-1], tl.int64)
    row_words = tl.cast(words_per_row, tl.int64)
    edge_row_stride = tl.cast(edge_stride, tl.int64)
    column_mask: tl.constexpr = BLOCK_COLUMNS - 1
    column_shift: tl.constexpr = 5
    active_column_blocks = (reference_count + BLOCK_COLUMNS - 1) // BLOCK_COLUMNS
    source_worker = tl.where(worker == 0, workers - 1, worker - 1)

    bands = (active_strips - worker + workers - 1) // workers
    for band in range(bands):
        strip = band * workers + worker
        row_start = strip * BLOCK_ROWS
        active_rows = tl.minimum(BLOCK_ROWS, predicted_count - row_start)
        row_active = row < active_rows
        global_row = (row_start + row).to(tl.int64)
        row_similarity_base = similarity + batch_similarity_base + global_row * similarity_row_stride
        row_route_base = (local_batch * predicted_limit + global_row) * row_words

        # Preserve the west boundary until each lane reaches column zero.
        current_match = negative_infinity
        current_gap = (row_start + row + 1).to(work) * boundary_gap
        previous_north_best = (row_start + row).to(work) * boundary_gap
        north_match_block = negative_infinity
        north_gap_block = negative_infinity
        south_match_block = negative_infinity
        south_gap_block = negative_infinity

        # Each lane visits its row in increasing column order. Process one
        # route word's worth of diagonals together to overlap score loads.
        carry = tl.full((BLOCK_ROWS,), 0, tl.uint32)
        shift = ((-row) & 7).to(tl.uint32) * 4
        need_south = strip + 1 < active_strips
        # Complete the last column block so every south edge is published at the same slot.
        diagonals = active_rows - 1 + active_column_blocks * BLOCK_COLUMNS
        for base in range(0, diagonals, 8):
            column_base = base - row
            samples = ()  # type: tuple[tl.tensor, ...]
            for j in tl.static_range(8):
                column = column_base + j
                active = row_active & (column >= 0) & (column < reference_count)
                sample = tl.load(row_similarity_base + column.to(tl.int64) * similarity_column_stride, active, 0.0).to(
                    work
                )
                if NEGATE_SIMILARITY:
                    sample = negate_float_bits(sample)
                samples += (sample,)

            if ((base & column_mask) == 0) & (base < reference_count):
                input_block = base >> column_shift
                active_columns = tl.minimum(BLOCK_COLUMNS, reference_count - base)
                if strip == 0:
                    north_match_block = negative_infinity
                    north_gap_block = (base + row + 1).to(work) * boundary_gap
                else:
                    if workers > 1:
                        source_band = tl.where(worker == 0, band - 1, band)
                        expected = source_band * active_column_blocks + input_block
                        previous_progress = progress + local_batch * programs_per_sample + source_worker
                        ready = tl.atomic_add(previous_progress, 0, sem="acquire")
                        while ready <= expected:
                            tl.inline_asm_elementwise(
                                "nanosleep.u32 64;",
                                "=r",
                                [],
                                dtype=tl.int32,
                                is_pure=False,
                                pack=1,
                            )
                            ready = tl.atomic_add(previous_progress, 0, sem="acquire")
                    north_base = (
                        ((local_batch * programs_per_sample + source_worker) * 2) * edge_row_stride + base + row
                    )
                    north_match_block = tl.load(edge_scores + north_base, row < active_columns, -float("inf")).to(work)
                    north_gap_block = tl.load(
                        edge_scores + north_base + edge_row_stride,
                        row < active_columns,
                        -float("inf"),
                    ).to(work)

            chunk = tl.full((BLOCK_ROWS,), 0, tl.uint32)
            for j in tl.static_range(8):
                diagonal = base + j
                column = column_base + j
                active = row_active & (column >= 0) & (column < reference_count)
                match_state = previous_north_best + samples[j]
                diagonal_slot = tl.full((BLOCK_ROWS,), diagonal & column_mask, tl.int32)
                top_match = tl.gather(north_match_block, diagonal_slot, 0)
                top_gap = tl.gather(north_gap_block, diagonal_slot, 0)
                north_match = tl.where(row == 0, top_match, tl.gather(current_match, above, 0))
                north_gap = tl.where(row == 0, top_gap, tl.gather(current_gap, above, 0))

                open_left = current_match + interior_gap
                open_up = north_match + interior_gap
                left_state = tl.maximum(open_left, current_gap, tl.PropagateNan.ALL)
                up_state = tl.maximum(open_up, north_gap, tl.PropagateNan.ALL)
                gap_left = left_state >= up_state
                gap_state = tl.maximum(left_state, up_state, tl.PropagateNan.ALL)
                gap_from_match = tl.where(gap_left, open_left >= current_gap, open_up >= north_gap)

                current_match = tl.where(active, match_state, current_match)
                current_gap = tl.where(active, gap_state, current_gap)
                previous_north_best = tl.where(
                    active, tl.maximum(north_match, north_gap, tl.PropagateNan.ALL), previous_north_best
                )

                route = (match_state >= gap_state).to(tl.uint32) | (gap_left.to(tl.uint32) << 1)
                route |= gap_from_match.to(tl.uint32) << 2
                chunk |= tl.where(active, route, 0) << (4 * j)

                south_column = diagonal - (BLOCK_ROWS - 1)
                south_slot = south_column & column_mask
                south_match = tl.gather(match_state, last_row_lane, 0)
                south_gap = tl.gather(gap_state, last_row_lane, 0)
                south_match_block = tl.where(row == south_slot, south_match, south_match_block)
                south_gap_block = tl.where(row == south_slot, south_gap, south_gap_block)
                if need_south & (south_column >= 0) & (south_slot == column_mask):
                    output_block = south_column >> column_shift
                    output_column_base = output_block * BLOCK_COLUMNS
                    output_active = row < (reference_count - output_column_base)
                    output_base = (
                        ((local_batch * programs_per_sample + worker) * 2) * edge_row_stride + output_column_base + row
                    )
                    tl.store(edge_scores + output_base, south_match_block, output_active)
                    tl.store(edge_scores + output_base + edge_row_stride, south_gap_block, output_active)
                    if workers > 1:
                        tl.debug_barrier()
                        tl.atomic_xchg(
                            progress + local_batch * programs_per_sample + worker,
                            band * active_column_blocks + output_block + 1,
                            sem="release",
                        )

            # Diagonals start at different column offsets in each lane. Shift
            # the chunk into row order, retaining up to seven trailing nibbles.
            packed = (chunk.to(tl.uint64) << shift) | carry.to(tl.uint64)
            carry = (packed >> 32).to(tl.uint32)
            word_column = column_base >> 3
            word_active = row_active & (column_base >= 0) & (word_column * 8 < reference_count)
            tl.store(routes + row_route_base + word_column, packed.to(tl.int32), word_active)


@triton.jit(do_not_specialize=("predicted_size", "reference_size", "words_per_row", "batch_start"))
def _trace_routes(
    routes,
    predicted_length,
    reference_length,
    mapping,
    predicted_size,
    reference_size,
    words_per_row,
    batch_start,
    batch_shape,
    length_strides,
    BLOCK_ROWS: tl.constexpr,
    program_start=None,
):
    local_batch = paged_program_id(program_start)
    batch_index = local_batch + tl.cast(batch_start, tl.int64)
    predicted_limit = tl.cast(predicted_size, tl.int64)
    reference_limit = tl.cast(reference_size, tl.int64)
    mapping_base = mapping + local_batch * reference_limit

    lane = tl.arange(0, BLOCK_ROWS).to(tl.int64)
    for column_base in range(0, reference_limit, BLOCK_ROWS):
        columns = column_base + lane
        tl.store(mapping_base + columns, -1, columns < reference_limit)
    tl.debug_barrier()

    row = _length(predicted_length, batch_index, batch_shape, length_strides[0], predicted_limit)
    column = _length(reference_length, batch_index, batch_shape, length_strides[1], reference_limit)
    # A match uses the preceding diagonal's winner; a skip traces a specific state.
    best_state: tl.constexpr = 0
    match_state: tl.constexpr = 1
    gap_state: tl.constexpr = 2
    state = tl.full((), best_state, tl.int32)
    cached_row = tl.full((), -1, tl.int64)
    cached_word_column = tl.full((), -1, tl.int64)
    words = tl.full((BLOCK_ROWS,), 0, tl.uint32)
    row_words = tl.cast(words_per_row, tl.int64)
    batch_route_base = routes + local_batch * predicted_limit * row_words

    while (row > 0) & (column > 0):
        row_index = row - 1
        column_index = column - 1
        word_column = column_index >> 3
        # Traceback moves up and left. Each pair of lanes caches two
        # adjacent words from one row, covering a 16 by 16 cell window.
        if (
            (cached_row - row_index >= BLOCK_ROWS // 2)
            | (cached_word_column - word_column >= 2)
            | (cached_word_column < 0)
        ):
            cached_row = row_index
            cached_word_column = word_column
            rows = row_index - lane // 2
            cols = word_column - lane % 2
            words = tl.load(batch_route_base + rows * row_words + cols, (rows >= 0) & (cols >= 0), 0).to(tl.uint32)
        slot = (cached_row - row_index) * 2 + cached_word_column - word_column
        # Exactly one lane owns the current route word.
        cached_word = tl.sum(tl.where(lane == slot, words, 0), 0).to(tl.uint32)
        route = (cached_word >> (4 * (column_index & 7).to(tl.uint32))) & 15
        take_match = (state == match_state) | ((state == best_state) & ((route & 1) != 0))
        left = (route & 2) != 0
        tl.store(mapping_base + column_index, row_index, take_match)
        row -= (take_match | ~left).to(tl.int64)
        column -= (take_match | left).to(tl.int64)
        state = tl.where(take_match, best_state, tl.where((route & 4) != 0, match_state, gap_state))
