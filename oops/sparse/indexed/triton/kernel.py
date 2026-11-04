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

from oops.core.triton import keyed_scan_add

from .layout import _feature_offset, _negate


@triton.jit
def _max_int32(left, right):
    return tl.maximum(left, right)


@triton.jit
def _write_rows(output, row, feature, sums, active, features, EVEN_FEATURES: tl.constexpr, HAS_BASE: tl.constexpr):
    mask = active[:, None] if EVEN_FEATURES else (active[:, None] & (feature[None, :] < features))
    address = output + row[:, None] * features + feature[None, :]
    if HAS_BASE:
        # Each completed row is written at most once, so output still holds its initialized base.
        sums += tl.load(address, mask, 0).to(sums.dtype)
    tl.store(address, sums, mask)


@triton.jit(do_not_specialize=("edges", "features", "row_stride"))
def _gather(
    values,
    indices,
    output,
    edges,
    features,
    row_stride,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    INDEX_STRIDE: tl.constexpr,
    CONTIGUOUS_FEATURES: tl.constexpr,
    EVEN_FEATURES: tl.constexpr,
    INDEX_INT32: tl.constexpr,
    NEGATE_VALUES: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_FEATURES: tl.constexpr,
):
    index_type: tl.constexpr = tl.int32 if INDEX_INT32 else tl.int64
    edges_index = edges.to(index_type)
    features_index = features.to(index_type)
    features_wide = features.to(tl.int64)
    row_stride_wide = row_stride.to(tl.int64)
    row_lane = tl.arange(0, BLOCK_ROWS).to(index_type)
    feature_lane = tl.arange(0, BLOCK_FEATURES).to(index_type)
    feature_tiles = tl.cdiv(features_index, BLOCK_FEATURES)
    programs = tl.cdiv(edges_index, BLOCK_ROWS) * feature_tiles
    for program in range(tl.program_id(0).to(index_type), programs, tl.num_programs(0).to(index_type)):
        row = (program // feature_tiles) * BLOCK_ROWS + row_lane
        feature = (program % feature_tiles) * BLOCK_FEATURES + feature_lane
        live = row < edges_index
        source = tl.load(indices + row.to(tl.int64) * INDEX_STRIDE, live, 0).to(tl.int64)
        active = live[:, None] if EVEN_FEATURES else (live[:, None] & (feature[None, :] < features_index))
        if CONTIGUOUS_FEATURES:
            feature_offset = feature.to(tl.int64)
        else:
            feature_offset = _feature_offset(feature.to(tl.int64), SHAPE, STRIDES)
        value = tl.load(values + source[:, None] * row_stride_wide + feature_offset[None, :], active, 0)
        if NEGATE_VALUES:
            value = _negate(value)
        tl.store(output + row[:, None].to(tl.int64) * features_wide + feature[None, :].to(tl.int64), value, active)


@triton.jit(do_not_specialize=("size", "features", "row_stride"))
def _initialize(
    base,
    output,
    size,
    features,
    row_stride,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    CONTIGUOUS_BASE: tl.constexpr,
    CONTIGUOUS_FEATURES: tl.constexpr,
    HAS_BASE: tl.constexpr,
    NEGATE_BASE: tl.constexpr,
    BLOCK_ELEMENTS: tl.constexpr,
):
    size_wide, features_wide = size.to(tl.int64), features.to(tl.int64)
    row_stride_wide = row_stride.to(tl.int64)
    lane = tl.arange(0, BLOCK_ELEMENTS).to(tl.int64)
    total = size_wide * features_wide
    for start in range(
        tl.program_id(0).to(tl.int64) * BLOCK_ELEMENTS,
        total,
        tl.num_programs(0).to(tl.int64) * BLOCK_ELEMENTS,
    ):
        slot = start + lane
        live = slot < total
        if HAS_BASE:
            if CONTIGUOUS_BASE:
                value = tl.load(base + slot, live, 0)
            else:
                row, feature = slot // features_wide, slot % features_wide
                if CONTIGUOUS_FEATURES:
                    feature_offset = feature
                else:
                    feature_offset = _feature_offset(feature, SHAPE, STRIDES)
                value = tl.load(base + row * row_stride_wide + feature_offset, live, 0)
            if NEGATE_BASE:
                value = _negate(value)
        else:
            value = tl.full((BLOCK_ELEMENTS,), 0, output.dtype.element_ty)
        tl.store(output + slot, value, live)


@triton.jit(do_not_specialize=("edges", "index_stride", "shift"))
def _radix_histogram(
    keys,
    counts,
    edges,
    index_stride,
    shift,
    FIRST_PASS: tl.constexpr,
    RADIX: tl.constexpr,
    BLOCK_EDGES: tl.constexpr,
):
    edges_wide = edges.to(tl.int64)
    stride_wide = index_stride.to(tl.int64)
    shift_wide = shift.to(tl.uint64)
    lane = tl.arange(0, BLOCK_EDGES).to(tl.int64)
    digits = tl.arange(0, RADIX).to(tl.int64)
    tiles = tl.cdiv(edges_wide, BLOCK_EDGES)
    for tile in range(tl.program_id(0).to(tl.int64), tiles, tl.num_programs(0).to(tl.int64)):
        position = tile * BLOCK_EDGES + lane
        live = position < edges_wide
        if FIRST_PASS:
            key = tl.load(keys + position * stride_wide, live, 0).to(tl.uint64)
        else:
            key = tl.load(keys + position, live, 0).to(tl.uint64)
        digit = ((key >> shift_wide) & (RADIX - 1)).to(tl.int32)
        histogram = tl.histogram(digit, RADIX, mask=live)
        tl.store(counts + digits * tiles + tile, histogram.to(counts.dtype.element_ty))


@triton.jit(do_not_specialize=("tiles",))
def _radix_scan(
    counts,
    totals,
    tiles,
    BLOCK_TILES: tl.constexpr,
):
    prefix_type: tl.constexpr = counts.dtype.element_ty
    tiles_wide = tiles.to(tl.int64)
    digit = tl.program_id(0).to(tl.int64)
    base = digit * tiles_wide
    tile_lane = tl.arange(0, BLOCK_TILES).to(tl.int64)
    carry = tl.full((), 0, prefix_type)
    for first_tile in range(0, tiles_wide, BLOCK_TILES):
        tile = first_tile + tile_lane
        active = tile < tiles_wide
        count = tl.load(counts + base + tile, active, 0)
        prefix = tl.cumsum(count, 0)
        tl.store(counts + base + tile, prefix - count + carry, active)
        carry += tl.sum(count, 0)
    tl.store(totals + digit, carry)


@triton.jit(do_not_specialize=("edges", "index_stride", "shift"))
def _radix_scatter(
    keys_in,
    order_in,
    counts,
    totals,
    keys_out,
    order_out,
    edges,
    index_stride,
    shift,
    FIRST_PASS: tl.constexpr,
    LOG_BLOCK: tl.constexpr,
    RADIX: tl.constexpr,
):
    BLOCK_EDGES: tl.constexpr = 1 << LOG_BLOCK
    key_type: tl.constexpr = keys_out.dtype.element_ty
    order_type: tl.constexpr = order_out.dtype.element_ty
    prefix_type: tl.constexpr = counts.dtype.element_ty
    edges_wide = edges.to(tl.int64)
    stride_wide = index_stride.to(tl.int64)
    shift_wide = shift.to(tl.uint64)
    lane = tl.arange(0, BLOCK_EDGES)
    lane_wide = lane.to(tl.int64)
    digits = tl.arange(0, RADIX).to(tl.int64)
    total = tl.load(totals + digits)
    digit_begin = tl.cumsum(total, 0) - total
    tiles = tl.cdiv(edges_wide, BLOCK_EDGES)

    for tile in range(tl.program_id(0).to(tl.int64), tiles, tl.num_programs(0).to(tl.int64)):
        position = tile * BLOCK_EDGES + lane_wide
        live = position < edges_wide
        if FIRST_PASS:
            raw_key = tl.load(keys_in + position * stride_wide, live, 0)
            order = position.to(order_type)
        else:
            raw_key = tl.load(keys_in + position, live, 0)
            order = tl.load(order_in + position, live, 0).to(order_type)
        key = raw_key.to(key_type)
        digit = ((key.to(tl.uint64) >> shift_wide) & (RADIX - 1)).to(tl.int32)
        pairs = tl.where(live, (digit << LOG_BLOCK) | lane, 2147483647)
        sorted_pairs = tl.sort(pairs, descending=False)
        sorted_live = sorted_pairs < 2147483647
        sorted_digit = tl.where(sorted_live, sorted_pairs >> LOG_BLOCK, 0)
        original_lane = tl.where(sorted_live, sorted_pairs & (BLOCK_EDGES - 1), 0)
        prior_digit = tl.gather(sorted_digit, tl.maximum(lane - 1, 0), 0)
        first_lane = tl.where((lane == 0) | (sorted_digit != prior_digit), lane, 0)
        local_rank = (lane - tl.associative_scan(first_lane, 0, _max_int32)).to(prefix_type)
        carry = tl.load(counts + sorted_digit.to(tl.int64) * tiles + tile, sorted_live, 0)
        base = tl.gather(digit_begin, sorted_digit, 0)
        target = (base + carry + local_rank).to(tl.int64)
        tl.store(keys_out + target, tl.gather(key, original_lane, 0), sorted_live)
        tl.store(order_out + target, tl.gather(order, original_lane, 0), sorted_live)


@triton.jit(do_not_specialize=("features", "edges", "tiles", "row_stride", "key_stride"))
def _scan_tiles(
    values,
    keys,
    order,
    output,
    carry_keys,
    carry_values,
    features,
    edges,
    tiles,
    row_stride,
    key_stride,
    VALUE_SHAPE: tl.constexpr,
    VALUE_STRIDES: tl.constexpr,
    CONTIGUOUS_FEATURES: tl.constexpr,
    EVEN_FEATURES: tl.constexpr,
    KEY_INT32: tl.constexpr,
    DOUBLE: tl.constexpr,
    HAS_ORDER: tl.constexpr,
    HAS_BASE: tl.constexpr,
    NEGATE_VALUES: tl.constexpr,
    BLOCK_EDGES: tl.constexpr,
    STEPS: tl.constexpr,
    BLOCK_FEATURES: tl.constexpr,
):
    CHUNK_EDGES: tl.constexpr = BLOCK_EDGES * STEPS
    features_wide, edges_wide, tiles_wide = features.to(tl.int64), edges.to(tl.int64), tiles.to(tl.int64)
    row_stride_wide = row_stride.to(tl.int64)
    key_stride_wide = key_stride.to(tl.int64)
    feature_tiles = tl.cdiv(features_wide, BLOCK_FEATURES)
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    key_type: tl.constexpr = tl.int32 if KEY_INT32 else tl.int64
    maximum_key: tl.constexpr = 2147483647 if KEY_INT32 else 9223372036854775807
    edge_lane = tl.arange(0, BLOCK_EDGES)
    feature_lane = tl.arange(0, BLOCK_FEATURES).to(tl.int64)
    single_active = tl.full((1,), True, tl.int1)
    zero_row = tl.full((1,), 0, tl.int64)

    for program in range(tl.program_id(0).to(tl.int64), tiles_wide * feature_tiles, tl.num_programs(0).to(tl.int64)):
        tile = program // feature_tiles
        feature_tile = program % feature_tiles
        feature = feature_tile * BLOCK_FEATURES + feature_lane
        if CONTIGUOUS_FEATURES:
            feature_offset = feature
        else:
            feature_offset = _feature_offset(feature, VALUE_SHAPE, VALUE_STRIDES)

        chunk_start = tile * CHUNK_EDGES
        chunk_end = tl.minimum(chunk_start + CHUNK_EDGES, edges_wide)

        first = tl.load(keys + chunk_start * key_stride_wide).to(key_type)
        last = tl.load(keys + (chunk_end - 1) * key_stride_wide).to(key_type)
        previous_key = tl.load(keys + (chunk_start - 1) * key_stride_wide, tile > 0, -1).to(key_type)
        next_key = tl.load(keys + chunk_end * key_stride_wide, chunk_end < edges_wide, -1).to(key_type)
        continues_left = (tile > 0) & (previous_key == first)
        continues_right = (chunk_end < edges_wide) & (next_key == last)

        if first == last:
            total = tl.full((BLOCK_FEATURES,), 0.0, work)
            for step in range(0, STEPS):
                sub_start = chunk_start + step * BLOCK_EDGES
                if sub_start < chunk_end:
                    position = sub_start + edge_lane.to(tl.int64)
                    live = position < chunk_end
                    if HAS_ORDER:
                        source = tl.load(order + position, live, 0).to(tl.int64)
                    else:
                        source = position
                    active = live[:, None] if EVEN_FEATURES else (live[:, None] & (feature[None, :] < features_wide))
                    loaded = tl.load(values + source[:, None] * row_stride_wide + feature_offset[None, :], active, 0)
                    if NEGATE_VALUES:
                        loaded = tl.where(active, _negate(loaded), 0)
                    total += tl.sum(loaded.to(work), 0)

            if (~continues_left) & (~continues_right):
                _write_rows(
                    output,
                    first.to(tl.int64) + zero_row,
                    feature,
                    total[None, :],
                    single_active,
                    features_wide,
                    EVEN_FEATURES,
                    HAS_BASE,
                )
                left_carry_key = tl.full((), maximum_key, key_type)
                right_carry_key = tl.full((), maximum_key, key_type)
                left_sum = tl.full((BLOCK_FEATURES,), 0.0, work)
                right_sum = tl.full((BLOCK_FEATURES,), 0.0, work)
            else:
                left_carry_key = tl.where(continues_left, first, maximum_key)
                right_carry_key = tl.where(continues_right, first, maximum_key)
                left_sum = tl.where(continues_left, total, 0.0)
                right_sum = tl.where((~continues_left) & continues_right, total, 0.0)
        else:
            run_key = first
            run_sum = tl.full((BLOCK_FEATURES,), 0.0, work)
            left_sum = tl.full((BLOCK_FEATURES,), 0.0, work)

            for step in range(0, STEPS):
                sub_start = chunk_start + step * BLOCK_EDGES
                if sub_start < chunk_end:
                    sub_end = tl.minimum(sub_start + BLOCK_EDGES, chunk_end)
                    position = sub_start + edge_lane.to(tl.int64)
                    live = position < chunk_end
                    row = tl.load(keys + position * key_stride_wide, live, maximum_key).to(key_type)
                    row = tl.where(live, row, maximum_key)
                    if HAS_ORDER:
                        source = tl.load(order + position, live, 0).to(tl.int64)
                    else:
                        source = position
                    active = live[:, None] if EVEN_FEATURES else (live[:, None] & (feature[None, :] < features_wide))
                    loaded = tl.load(values + source[:, None] * row_stride_wide + feature_offset[None, :], active, 0)
                    if NEGATE_VALUES:
                        loaded = tl.where(active, _negate(loaded), 0)
                    payload = loaded.to(work)

                    sub_first = tl.load(keys + sub_start * key_stride_wide).to(key_type)
                    if (step > 0) & (sub_first != run_key):
                        if continues_left & (run_key == first):
                            left_sum = run_sum
                        else:
                            _write_rows(
                                output,
                                run_key.to(tl.int64) + zero_row,
                                feature,
                                run_sum[None, :],
                                single_active,
                                features_wide,
                                EVEN_FEATURES,
                                HAS_BASE,
                            )
                        run_sum = tl.full((BLOCK_FEATURES,), 0.0, work)

                    payload = tl.where((edge_lane == 0)[:, None], payload + run_sum[None, :], payload)
                    broadcast_rows = tl.broadcast_to(row[:, None], (BLOCK_EDGES, BLOCK_FEATURES))
                    _, sums = tl.associative_scan((broadcast_rows, payload), 0, keyed_scan_add)
                    following = tl.gather(row, tl.minimum(edge_lane + 1, BLOCK_EDGES - 1), 0)
                    sub_last_local = (sub_end - sub_start).to(tl.int32) - 1
                    sub_interior_end = live & (edge_lane < sub_last_local) & (row != following)

                    if continues_left:
                        first_mask = sub_interior_end & (row == first)
                        if tl.max(first_mask.to(tl.int32), 0) != 0:
                            left_sum = tl.sum(tl.where(first_mask[:, None], sums, 0.0), 0)

                    write_active = sub_interior_end & (~(continues_left & (row == first)))
                    _write_rows(
                        output,
                        row.to(tl.int64),
                        feature,
                        sums,
                        write_active,
                        features_wide,
                        EVEN_FEATURES,
                        HAS_BASE,
                    )
                    run_key = tl.load(keys + (sub_end - 1) * key_stride_wide).to(key_type)
                    run_sum = tl.sum(tl.where((edge_lane == sub_last_local)[:, None], sums, 0.0), 0)

            left_carry_key = tl.where(continues_left, first, maximum_key)
            right_carry_key = tl.where(continues_right, last, maximum_key)
            if continues_right:
                right_sum = run_sum
            else:
                _write_rows(
                    output,
                    run_key.to(tl.int64) + zero_row,
                    feature,
                    run_sum[None, :],
                    single_active,
                    features_wide,
                    EVEN_FEATURES,
                    HAS_BASE,
                )
                right_sum = tl.full((BLOCK_FEATURES,), 0.0, work)

        feature_active = True if EVEN_FEATURES else (feature < features_wide)
        first_offset = (2 * tile) * features_wide + feature
        if left_carry_key < maximum_key:
            tl.store(carry_values + first_offset, left_sum, feature_active)
        if right_carry_key < maximum_key:
            tl.store(carry_values + first_offset + features_wide, right_sum, feature_active)
        if feature_tile == 0:
            tl.store(carry_keys + 2 * tile, left_carry_key)
            tl.store(carry_keys + 2 * tile + 1, right_carry_key)


@triton.jit(do_not_specialize=("features", "num_carries", "carry_tiles"))
def _finish_carries(
    carry_keys,
    carry_values,
    output,
    features,
    num_carries,
    carry_tiles,
    EVEN_FEATURES: tl.constexpr,
    KEY_INT32: tl.constexpr,
    DOUBLE: tl.constexpr,
    HAS_BASE: tl.constexpr,
    BLOCK_CARRIES: tl.constexpr,
    BLOCK_FEATURES: tl.constexpr,
):
    features_wide = features.to(tl.int64)
    carries_wide = num_carries.to(tl.int64)
    carry_tiles_wide = carry_tiles.to(tl.int64)
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    key_type: tl.constexpr = tl.int32 if KEY_INT32 else tl.int64
    maximum_key: tl.constexpr = 2147483647 if KEY_INT32 else 9223372036854775807
    lane = tl.arange(0, BLOCK_CARRIES)
    lane_wide = lane.to(tl.int64)
    feature_lane = tl.arange(0, BLOCK_FEATURES).to(tl.int64)
    feature_tiles = tl.cdiv(features_wide, BLOCK_FEATURES)
    single_active = tl.full((1,), True, tl.int1)
    zero_row = tl.full((1,), 0, tl.int64)

    for program in range(
        tl.program_id(0).to(tl.int64), carry_tiles_wide * feature_tiles, tl.num_programs(0).to(tl.int64)
    ):
        chunk = program // feature_tiles
        feature_tile = program % feature_tiles
        feature = feature_tile * BLOCK_FEATURES + feature_lane

        start = chunk * BLOCK_CARRIES
        end = tl.minimum(start + BLOCK_CARRIES, carries_wide)
        position = start + lane_wide
        live = position < carries_wide
        row = tl.load(carry_keys + position, live, maximum_key).to(key_type)
        row = tl.where(live, row, maximum_key)

        if tl.min(row, 0) < maximum_key:
            first_key = tl.load(carry_keys + start).to(key_type)
            previous_key = tl.load(carry_keys + start - 1, chunk > 0, maximum_key).to(key_type)
            continues_left = (chunk > 0) & (first_key < maximum_key) & (previous_key == first_key)
            owned = (row < maximum_key) & (~(continues_left & (row == first_key)))

            if tl.max(owned.to(tl.int32), 0) != 0:
                last_key = tl.load(carry_keys + end - 1).to(key_type)
                next_key = tl.load(carry_keys + end, end < carries_wide, maximum_key).to(key_type)
                continues_right = (end < carries_wide) & (last_key < maximum_key) & (next_key == last_key)

                active = owned[:, None] if EVEN_FEATURES else (owned[:, None] & (feature[None, :] < features_wide))
                payload = tl.load(carry_values + position[:, None] * features_wide + feature[None, :], active, 0.0).to(
                    work
                )
                broadcast_rows = tl.broadcast_to(row[:, None], (BLOCK_CARRIES, BLOCK_FEATURES))
                _, sums = tl.associative_scan((broadcast_rows, payload), 0, keyed_scan_add)
                following = tl.gather(row, tl.minimum(lane + 1, BLOCK_CARRIES - 1), 0)
                endpoint = owned & ((lane == BLOCK_CARRIES - 1) | (row != following))
                write_active = endpoint & (~(continues_right & (row == last_key)))
                _write_rows(
                    output, row.to(tl.int64), feature, sums, write_active, features_wide, EVEN_FEATURES, HAS_BASE
                )

                if continues_right:
                    last_local = (end - start).to(tl.int32) - 1
                    tail_sum = tl.sum(tl.where((lane == last_local)[:, None], sums, 0.0), 0)
                    low_end = end
                    high_end = carries_wide
                    while low_end < high_end:
                        mid_end = (low_end + high_end) // 2
                        mid_key = tl.load(carry_keys + mid_end).to(key_type)
                        is_match = mid_key == last_key
                        low_end = tl.where(is_match, mid_end + 1, low_end)
                        high_end = tl.where(is_match, high_end, mid_end)
                    run_end = low_end
                    for scan_position in range(end, run_end, BLOCK_CARRIES):
                        chunk_position = scan_position + lane_wide
                        chunk_match = chunk_position < run_end
                        chunk_active = (
                            chunk_match[:, None]
                            if EVEN_FEATURES
                            else (chunk_match[:, None] & (feature[None, :] < features_wide))
                        )
                        chunk_values = tl.load(
                            carry_values + chunk_position[:, None] * features_wide + feature[None, :],
                            chunk_active,
                            0.0,
                        ).to(work)
                        tail_sum += tl.sum(chunk_values, 0)
                    _write_rows(
                        output,
                        last_key.to(tl.int64) + zero_row,
                        feature,
                        tail_sum[None, :],
                        single_active,
                        features_wide,
                        EVEN_FEATURES,
                        HAS_BASE,
                    )
