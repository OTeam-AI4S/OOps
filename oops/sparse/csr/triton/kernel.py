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

from oops.core.triton import keyed_scan_add, negate_float_bits

from .indexing import bounded_edge_offset, feature_storage_offset, load_csr_features, load_row_offset, row_for_edge


@triton.jit
def _merge_partials(
    partial_ptr,
    output_ptr,
    features,
    reduction: tl.constexpr,
    segment_parts: tl.constexpr,
    block_features: tl.constexpr,
):
    segment = tl.program_id(0).to(tl.int64)
    columns = tl.program_id(1) * block_features + tl.arange(0, block_features)
    parts = tl.arange(0, segment_parts)
    partial = tl.load(
        partial_ptr + (segment * segment_parts + parts[:, None]) * features + columns[None, :],
        mask=(columns < features)[None, :],
        other=0,
    )
    if reduction == "max":
        value = tl.max(partial, 0)
    else:
        value = tl.sum(partial, 0)
    tl.store(output_ptr + segment * features + columns, value, mask=columns < features)


@triton.jit
def long_start_bucket(offsets_ptr, num_edges, num_segments, bucket, threshold: tl.constexpr):
    # A qualifying row belongs to the bucket floor(start / threshold).
    edge = (bucket + 1) * threshold - 1
    low = tl.full((), 0, tl.int64)
    high = tl.cast(num_segments, tl.int64)
    while low + 1 < high:
        middle = (low + high) // 2
        offset = bounded_edge_offset(tl.load(offsets_ptr + middle), num_edges)
        take_right = offset <= edge
        low = tl.where(take_right, middle, low)
        high = tl.where(take_right, high, middle)
    start = bounded_edge_offset(tl.load(offsets_ptr + low), num_edges)
    stop = bounded_edge_offset(tl.load(offsets_ptr + low + 1), num_edges)
    active = (stop - start >= threshold) & (start // threshold == bucket)
    return low, start, stop, active


@triton.jit
def _sum_scan_load(
    values_ptr,
    order_ptr,
    coefficient_ptr,
    edge,
    column,
    row_live,
    mask,
    features,
    use_float64: tl.constexpr,
    coefficient_channels: tl.constexpr,
    value_layout: tl.constexpr,
    coefficient_layout: tl.constexpr,
    valid_rows_ptr=None,
    valid_row_stride: tl.constexpr = 0,
):
    if coefficient_channels:
        edge = tl.load(order_ptr + edge, row_live, 0).to(tl.int64)
    if valid_rows_ptr is not None:
        active = tl.load(valid_rows_ptr + edge * valid_row_stride, mask=row_live, other=0).to(tl.int1)
        mask &= active[:, None]
    work_dtype: tl.constexpr = tl.float64 if use_float64 else tl.float32
    values = load_csr_features(values_ptr, edge[:, None], column[None, :], features, mask, 0, work_dtype, value_layout)
    if coefficient_channels:
        groups = features // coefficient_channels
        group = column // coefficient_channels
        values *= load_csr_features(
            coefficient_ptr, edge[:, None], group[None, :], groups, mask, 0, work_dtype, coefficient_layout
        )
    return values


@triton.jit
def _sum_scan_chunks(
    values_ptr,
    offsets_ptr,
    partial_ptr,
    output_ptr,
    num_edges,
    num_rows,
    features,
    feature_base,
    chunk_base,
    wave_features,
    use_float64: tl.constexpr,
    offsets_negative: tl.constexpr,
    search_steps: tl.constexpr,
    block_edges: tl.constexpr,
    block_features: tl.constexpr,
    feature_tiles: tl.constexpr,
    order_ptr,
    coefficient_ptr,
    coefficient_channels: tl.constexpr,
    value_layout: tl.constexpr,
    coefficient_layout: tl.constexpr,
    segment_ids=None,
    id_stride: tl.constexpr = 1,
    ids_negative: tl.constexpr = False,
):
    row_dtype: tl.constexpr = tl.int64 if search_steps > 31 else tl.int32
    program = tl.program_id(0)
    local_chunk = (program // feature_tiles).to(tl.int64)
    feature_tile = (program % feature_tiles).to(tl.int64)
    chunk = chunk_base + local_chunk
    begin = chunk * block_edges
    stop = tl.minimum(begin + block_edges, num_edges)
    edge = begin + tl.arange(0, block_edges).to(tl.int64)
    local_column = feature_tile * block_features + tl.arange(0, block_features)
    column = feature_base + local_column
    column_live = (column < features) & (local_column < wave_features)
    first_row, first_start, first_stop, first_live = row_for_edge(
        offsets_ptr,
        begin,
        num_rows,
        num_edges,
        offsets_negative,
        1,
        search_steps,
        row_dtype,
        segment_ids,
        id_stride,
        ids_negative,
    )
    uniform_row = first_live & (first_stop >= stop)
    boundary_only = tl.full((), False, tl.int1)
    if coefficient_channels == 0:  # noqa: SIM102 - keep Triton constexpr and runtime conditions separate
        if first_live & (first_start < begin) & (first_stop < stop):
            next_row = first_row.to(tl.int64) + 1
            next_stop = load_row_offset(offsets_ptr, next_row + 1, next_row < num_rows, num_edges, offsets_negative)
            boundary_only = next_stop > stop
            # An empty adjacent row can hide the right fragment.
            if next_stop == first_stop:
                _, last_start, last_stop, last_live = row_for_edge(
                    offsets_ptr,
                    stop - 1,
                    num_rows,
                    num_edges,
                    offsets_negative,
                    1,
                    search_steps,
                    row_dtype,
                    segment_ids,
                    id_stride,
                    ids_negative,
                )
                boundary_only = last_live & (last_start == first_stop) & (last_stop > stop)

    # A chunk with no internal row needs only its fragment totals.
    if uniform_row | boundary_only:
        chunk_live = edge < stop
        chunk_value = _sum_scan_load(
            values_ptr,
            order_ptr,
            coefficient_ptr,
            edge,
            column,
            chunk_live,
            chunk_live[:, None] & column_live[None, :],
            features,
            use_float64,
            coefficient_channels,
            value_layout,
            coefficient_layout,
        )
        chunk_partial = partial_ptr + local_chunk * 2 * wave_features + local_column
        if boundary_only:
            left = edge[:, None] < first_stop
            left_total = tl.sum(tl.where(left, chunk_value, 0.0), 0)
            right_total = tl.sum(tl.where(left, 0.0, chunk_value), 0)
            tl.store(chunk_partial, left_total, column_live)
            tl.store(chunk_partial + wave_features, right_total, column_live)
        else:
            uniform_total = tl.sum(chunk_value, 0)
            if (first_start == begin) & (first_stop == stop):
                tl.store(output_ptr + first_row.to(tl.int64) * features + column, uniform_total, column_live)
            else:
                tl.store(chunk_partial, uniform_total, column_live)
    else:
        row, row_start, row_stop, covered = row_for_edge(
            offsets_ptr,
            edge,
            num_rows,
            num_edges,
            offsets_negative,
            1,
            search_steps,
            row_dtype,
            segment_ids,
            id_stride,
            ids_negative,
        )
        mixed_mask = covered[:, None] & column_live[None, :]
        mixed_value = _sum_scan_load(
            values_ptr,
            order_ptr,
            coefficient_ptr,
            edge,
            column,
            covered,
            mixed_mask,
            features,
            use_float64,
            coefficient_channels,
            value_layout,
            coefficient_layout,
        )
        tags = tl.broadcast_to(row[:, None], (block_edges, block_features))
        _prefix_rows, prefix = tl.associative_scan((tags, mixed_value), 0, keyed_scan_add)
        endpoint = covered & ((edge + 1 == row_stop) | (edge + 1 == stop))
        complete = (row_start >= begin) & (row_stop <= stop)
        tl.store(
            output_ptr + row[:, None].to(tl.int64) * features + column[None, :],
            prefix,
            endpoint[:, None] & complete[:, None] & mixed_mask,
        )
        slot = (row_start > begin).to(tl.int64)
        partial = (local_chunk * 2 + slot[:, None]) * wave_features + local_column[None, :]
        tl.store(partial_ptr + partial, prefix, endpoint[:, None] & ~complete[:, None] & mixed_mask)


@triton.jit
def _sum_merge_load(
    partial_ptr, chunk, first_chunk, unaligned_start, last_current, chunk_base, wave_features, local_column, column_live
):
    slot = ((chunk == first_chunk) & unaligned_start).to(tl.int64)
    offset = (2 * (chunk - chunk_base) + slot)[:, None] * wave_features + local_column[None, :]
    return tl.load(partial_ptr + offset, (chunk < last_current)[:, None] & column_live[None, :], 0)


@triton.jit
def _sum_scan_merge(
    offsets_ptr,
    partial_ptr,
    carry_ptr,
    output_ptr,
    num_edges,
    num_rows,
    output_rows,
    features,
    feature_base,
    wave_features,
    chunk_base,
    wave_chunks,
    carry_slot,
    row_tile_base,
    use_float64: tl.constexpr,
    offsets_negative: tl.constexpr,
    block_edges: tl.constexpr,
    block_features: tl.constexpr,
    block_partials: tl.constexpr,
    block_rows: tl.constexpr,
):
    chunk_base = tl.cast(chunk_base, tl.int64)
    row_tile = tl.program_id(0).to(tl.int64)
    if row_tile_base is not None:
        row_tile += tl.cast(row_tile_base, tl.int64)
    row_base = row_tile * block_rows
    row_lanes = tl.arange(0, block_rows)
    row = row_base + row_lanes
    row_live = row < output_rows
    local_column = tl.program_id(1).to(tl.int64) * block_features + tl.arange(0, block_features)
    column = feature_base + local_column
    column_live = (column < features) & (local_column < wave_features)
    start = load_row_offset(offsets_ptr, row, row_live & (row < num_rows), num_edges, offsets_negative)
    stop = load_row_offset(offsets_ptr, row + 1, row_live & (row < num_rows), num_edges, offsets_negative)
    wave_begin = chunk_base * block_edges
    wave_end = tl.minimum((chunk_base + wave_chunks) * block_edges, num_edges)
    destination = output_ptr + row[:, None] * features + column[None, :]
    if chunk_base == 0:
        empty = row_live & (start == stop)
        tl.store(destination, 0, empty[:, None] & column_live[None, :])
    first = start // block_edges
    last = (stop - 1) // block_edges
    overlap = row_live & (start < stop) & (first != last) & (start < wave_end) & (stop > wave_begin)
    ready = tl.where(overlap, row_lanes, -1)
    lane = tl.max(ready, 0)
    while lane >= 0:
        current = row_base + lane
        begin = load_row_offset(offsets_ptr, current, True, num_edges, offsets_negative)
        end = load_row_offset(offsets_ptr, current + 1, True, num_edges, offsets_negative)
        first_chunk = begin // block_edges
        first_current = tl.maximum(first_chunk, chunk_base)
        last_current = tl.minimum((end - 1) // block_edges + 1, chunk_base + wave_chunks)
        unaligned_start = begin % block_edges != 0
        acc_dtype: tl.constexpr = tl.float64 if use_float64 else tl.float32
        if last_current - first_current <= 2:
            short_chunk = first_current + tl.arange(0, 2).to(tl.int64)
            short_values = _sum_merge_load(
                partial_ptr,
                short_chunk,
                first_chunk,
                unaligned_start,
                last_current,
                chunk_base,
                wave_features,
                local_column,
                column_live,
            )
            total = tl.sum(tl.full((2, block_features), 0, acc_dtype) + short_values, 0)
        else:
            accumulator = tl.full((block_partials, block_features), 0, acc_dtype)
            for base in range(first_current, last_current, block_partials):
                chunk = base + tl.arange(0, block_partials).to(tl.int64)
                accumulator += _sum_merge_load(
                    partial_ptr,
                    chunk,
                    first_chunk,
                    unaligned_start,
                    last_current,
                    chunk_base,
                    wave_features,
                    local_column,
                    column_live,
                )
            total = tl.sum(accumulator, 0)
        # CSR intervals are disjoint, so a wave boundary has at most one carry owner.
        if begin < wave_begin:
            total += tl.load(carry_ptr + carry_slot * wave_features + local_column, column_live, 0)
        if end > wave_end:
            tl.store(carry_ptr + (1 - carry_slot) * wave_features + local_column, total, column_live)
        else:
            tl.store(output_ptr + current * features + column, total, column_live)
        ready = tl.where(row_lanes == lane, -1, ready)
        lane = tl.max(ready, 0)


@triton.jit
def _sum_gather_backward(
    grad_ptr,
    offsets_ptr,
    result_ptr,
    num_edges,
    num_rows,
    features,
    feature_base,
    chunk_base,
    row_stride,
    feature_shape: tl.constexpr,
    feature_strides: tl.constexpr,
    grad_negative: tl.constexpr,
    offsets_negative: tl.constexpr,
    offset_stride: tl.constexpr,
    search_steps: tl.constexpr,
    block_edges: tl.constexpr,
    block_features: tl.constexpr,
    feature_tiles: tl.constexpr,
    segment_ids=None,
    id_stride: tl.constexpr = 1,
    ids_negative: tl.constexpr = False,
):
    row_dtype: tl.constexpr = tl.int64 if search_steps > 31 else tl.int32
    program = tl.program_id(0)
    chunk = chunk_base + (program // feature_tiles).to(tl.int64)
    feature_tile = (program % feature_tiles).to(tl.int64)
    begin = chunk * block_edges
    stop = tl.minimum(begin + block_edges, num_edges)
    edge = begin + tl.arange(0, block_edges).to(tl.int64)
    column = feature_base + feature_tile * block_features + tl.arange(0, block_features)
    column_live = column < features
    feature_offset = feature_storage_offset(column, feature_shape, feature_strides)
    first_row, _first_start, first_stop, first_live = row_for_edge(
        offsets_ptr,
        begin,
        num_rows,
        num_edges,
        offsets_negative,
        offset_stride,
        search_steps,
        row_dtype,
        segment_ids,
        id_stride,
        ids_negative,
    )
    if first_live & (first_stop >= stop):
        gradient_vector = tl.load(grad_ptr + first_row.to(tl.int64) * row_stride + feature_offset, column_live, 0)
        if grad_negative:
            gradient_vector = negate_float_bits(gradient_vector)
        tl.store(
            result_ptr + edge[:, None] * features + column[None, :],
            gradient_vector[None, :],
            (edge < stop)[:, None] & column_live[None, :],
        )
    else:
        row, _mixed_start, _mixed_stop, covered = row_for_edge(
            offsets_ptr,
            edge,
            num_rows,
            num_edges,
            offsets_negative,
            offset_stride,
            search_steps,
            row_dtype,
            segment_ids,
            id_stride,
            ids_negative,
        )
        gradient_matrix = tl.load(
            grad_ptr + row[:, None].to(tl.int64) * row_stride + feature_offset[None, :],
            covered[:, None] & column_live[None, :],
            0,
        )
        if grad_negative:
            gradient_matrix = tl.where(covered[:, None], negate_float_bits(gradient_matrix), gradient_matrix)
        tl.store(
            result_ptr + edge[:, None] * features + column[None, :],
            gradient_matrix,
            (edge < num_edges)[:, None] & column_live[None, :],
        )
