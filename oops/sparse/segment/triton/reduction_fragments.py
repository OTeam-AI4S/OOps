# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import triton
import triton.language as tl

from oops.core.triton import feature_tile_id, maximum_nan

from ...csr.triton.fragments import relative_continuation, row_interval
from ...csr.triton.indexing import load_csr_features
from .kernel import _clear_uncovered_edges


@triton.jit
def _continuation(
    offsets,
    bucket,
    rows,
    edges,
    tile_edges: tl.constexpr,
    search_steps: tl.constexpr,
    offset_stride: tl.constexpr,
    offsets_negative: tl.constexpr,
):
    row, start, stop, begin, live = relative_continuation(
        offsets,
        bucket + 1,
        rows,
        edges,
        offset_stride,
        search_steps,
        tile_edges,
        return_row=True,
        negative=offsets_negative,
    )
    return row.to(tl.int64), start, stop, begin, live & (stop - begin >= tile_edges)


@triton.jit
def _fragment_end(stop, begin, tile_edges: tl.constexpr):
    return tl.where(stop - begin < 2 * tile_edges, stop, begin + tile_edges)


@triton.jit
def _descriptor_pointer(partials, boundaries, features):
    return (partials + 2 * tl.cast(boundaries, tl.int64) * features).to(tl.pointer_type(tl.int64))


@triton.jit
def _count_pointer(partials, boundaries, features, count_dtype: tl.constexpr):
    descriptors = _descriptor_pointer(partials, boundaries, features)
    return (descriptors + 3 * tl.cast(boundaries, tl.int64)).to(tl.pointer_type(count_dtype))


@triton.jit
def _boundary(
    offsets,
    partials,
    bucket,
    boundaries,
    rows,
    edges,
    features,
    tile_edges: tl.constexpr,
    search_steps: tl.constexpr,
    offset_stride: tl.constexpr,
    offsets_negative: tl.constexpr,
):
    row, start, stop, begin, live = _continuation(
        offsets, bucket, rows, edges, tile_edges, search_steps, offset_stride, offsets_negative
    )
    if feature_tile_id() == 0:
        descriptor = _descriptor_pointer(partials, boundaries, features)
        tl.store(descriptor + 3 * bucket, tl.where(live, row, -1))
        tl.store(descriptor + 3 * bucket + 1, start, live)
        tl.store(descriptor + 3 * bucket + 2, stop, live)
    return row, start, stop, begin, live


@triton.jit
def _read_boundary(partials, bucket, boundaries, features):
    descriptor = _descriptor_pointer(partials, boundaries, features)
    row = tl.load(descriptor + 3 * bucket)
    start = tl.load(descriptor + 3 * bucket + 1, row >= 0, 0)
    stop = tl.load(descriptor + 3 * bucket + 2, row >= 0, 0)
    return row, start, stop


@triton.jit
def _matches_maximum(value, maximum):
    # A NaN in a live value always makes the segment maximum NaN.
    return (value == maximum) | (value != value)


@triton.jit
def _combine_max_count(left_max, left_count, right_max, right_count):
    maximum = maximum_nan(left_max, right_max)
    count = tl.where(_matches_maximum(left_max, maximum), left_count, 0) + tl.where(
        _matches_maximum(right_max, maximum), right_count, 0
    )
    return maximum, count


@triton.jit
def _reduce_fragment(
    values,
    start,
    stop,
    columns,
    features,
    pack: tl.constexpr,
    block_edges: tl.constexpr,
    block_features: tl.constexpr,
    use_float64: tl.constexpr,
    values_layout: tl.constexpr,
    count_dtype: tl.constexpr = None,
    sum_values: tl.constexpr = False,
):
    initial: tl.constexpr = 0.0 if sum_values else -float("inf")
    work: tl.constexpr = tl.float64 if use_float64 else tl.float32
    accum = tl.full((pack, block_edges, block_features), initial, work)
    if count_dtype is not None:
        matches = tl.full((pack, block_edges, block_features), 0, count_dtype)
    lanes = tl.arange(0, block_edges).to(tl.int64)
    extent = tl.max(stop - start, 0)
    for step in range(0, extent, block_edges):
        edge = start[:, None] + step + lanes[None, :]
        live = (edge < stop[:, None])[:, :, None] & (columns < features)[None, None, :]
        value = load_csr_features(
            values, edge[:, :, None], columns[None, None, :], features, live, initial, work, values_layout
        )
        if sum_values:
            accum += value
        elif count_dtype is not None:
            accum, matches = _combine_max_count(accum, matches, value, live.to(count_dtype))
        else:
            accum = maximum_nan(accum, value)
    reduced = tl.sum(accum, 1) if sum_values else tl.reduce(accum, 1, maximum_nan)
    if count_dtype is not None:
        count = tl.sum(tl.where(_matches_maximum(accum, reduced[:, None, :]), matches, 0), 1)
    else:
        count = tl.full((pack, block_features), 0, tl.int32)
    return reduced, count


@triton.jit
def _merge_partials(
    partials,
    first_bucket,
    parts,
    columns,
    features,
    pack: tl.constexpr,
    block_features: tl.constexpr,
    block_parts: tl.constexpr,
    use_float64: tl.constexpr,
    partial_counts=None,
    count_dtype: tl.constexpr = None,
    sum_values: tl.constexpr = False,
):
    initial: tl.constexpr = 0.0 if sum_values else -float("inf")
    work: tl.constexpr = tl.float64 if use_float64 else tl.float32
    accum = tl.full((pack, block_features), initial, work)
    if count_dtype is not None:
        matches = tl.full((pack, block_features), 0, count_dtype)
    extent = tl.max(parts, 0)
    for begin in range(0, extent, block_parts):
        position = begin + tl.arange(0, block_parts)
        slot = tl.where(
            position[None, :] == 0, 2 * first_bucket[:, None], 2 * (first_bucket[:, None] + position[None, :] - 1) + 1
        )
        indices = slot[:, :, None] * features + columns[None, None, :]
        live = (position[None, :] < parts[:, None])[:, :, None] & (columns < features)[None, None, :]
        values = tl.load(partials + indices, mask=live, other=initial)
        if sum_values:
            accum += tl.sum(values, 1)
        elif count_dtype is not None:
            local_maximum = tl.reduce(values, 1, maximum_nan)
            local_counts = tl.load(partial_counts + indices, mask=live, other=0)
            local_count = tl.sum(tl.where(_matches_maximum(values, local_maximum[:, None, :]), local_counts, 0), 1)
            accum, matches = _combine_max_count(accum, matches, local_maximum, local_count)
        else:
            accum = maximum_nan(accum, tl.reduce(values, 1, maximum_nan))
    if count_dtype is None:
        matches = tl.full((pack, block_features), 0, tl.int32)
    return accum, matches


@triton.jit
def _fragment_forward(
    values,
    offsets,
    output,
    counts,
    partials,
    edges,
    rows,
    out_rows,
    features,
    boundaries,
    groups,
    tile_edges: tl.constexpr,
    search_steps: tl.constexpr,
    pack: tl.constexpr,
    block_edges: tl.constexpr,
    block_features: tl.constexpr,
    use_float64: tl.constexpr,
    wide_counts: tl.constexpr,
    values_layout: tl.constexpr,
    offset_stride: tl.constexpr,
    offsets_negative: tl.constexpr,
    first_tile: tl.constexpr,
    grid_stride: tl.constexpr = False,
    inspect_empty_tiles: tl.constexpr = False,
    counts_by_start: tl.constexpr = False,
    sum_values: tl.constexpr = False,
):
    count_dtype: tl.constexpr = (tl.int64 if wide_counts else tl.int32) if counts is not None else None
    first = tl.program_id(0).to(tl.int64)
    stride = tl.num_programs(0).to(tl.int64)
    tiles = 1 if not grid_stride else (groups + boundaries - first - 1) // stride + 1
    for step in range(tiles):
        work = first + step * stride
        columns = (first_tile + feature_tile_id()) * block_features + tl.arange(0, block_features)
        if work < groups:
            row = work * pack + tl.arange(0, pack)
            empty = False
            if inspect_empty_tiles:
                first_row = tl.minimum(work * pack, rows)
                last_row = tl.minimum((work + 1) * pack, rows)
                empty = tl.load(offsets + first_row * offset_stride) == tl.load(offsets + last_row * offset_stride)
            if empty:
                index = row[:, None] * features + columns[None, :]
                live_column = columns < features
                initial: tl.constexpr = 0.0 if sum_values else -float("inf")
                tl.store(output + index, initial, (row < out_rows)[:, None] & live_column[None, :])
                if counts is not None and not counts_by_start:
                    tl.store(counts + index, 0, (row < rows)[:, None] & live_column[None, :])
            else:
                start, stop = row_interval(offsets, row, rows, edges, offset_stride, offsets_negative)
                end = _fragment_end(stop, start, tile_edges)
                reduced, count = _reduce_fragment(
                    values,
                    start,
                    end,
                    columns,
                    features,
                    pack,
                    block_edges,
                    block_features,
                    use_float64,
                    values_layout,
                    count_dtype,
                    sum_values,
                )
                split = stop - start >= 2 * tile_edges
                live_column = columns < features
                slot = 2 * (start // tile_edges)
                tl.store(
                    partials + slot[:, None] * features + columns[None, :],
                    reduced,
                    mask=split[:, None] & live_column[None, :],
                )
                if counts is not None:
                    partial_counts = _count_pointer(partials, boundaries, features, count_dtype)
                    tl.store(
                        partial_counts + slot[:, None] * features + columns[None, :],
                        count,
                        mask=split[:, None] & live_column[None, :],
                    )
                if counts is not None:
                    count_rows = start if counts_by_start else row
                    count_live = (row < rows) & ~split
                    if counts_by_start:
                        count_live &= start < stop
                    tl.store(
                        counts + count_rows[:, None] * features + columns[None, :],
                        count,
                        mask=count_live[:, None] & live_column[None, :],
                    )
                tl.store(
                    output + row[:, None] * features + columns[None, :],
                    reduced,
                    mask=((row < out_rows) & ~split)[:, None] & live_column[None, :],
                )
        else:
            bucket = work - groups
            _, _, fragment_stop, begin, live = _boundary(
                offsets,
                partials,
                bucket,
                boundaries,
                rows,
                edges,
                features,
                tile_edges,
                search_steps,
                offset_stride,
                offsets_negative,
            )
            if live:
                fragment_value, fragment_count = _reduce_fragment(
                    values,
                    begin + tl.arange(0, 1),
                    _fragment_end(fragment_stop, begin, tile_edges) + tl.arange(0, 1),
                    columns,
                    features,
                    1,
                    block_edges,
                    block_features,
                    use_float64,
                    values_layout,
                    count_dtype,
                    sum_values,
                )
                index = (2 * bucket + 1) * features + columns[None, :]
                mask = (columns < features)[None, :]
                tl.store(partials + index, fragment_value, mask=mask)
                if counts is not None:
                    split_counts = _count_pointer(partials, boundaries, features, count_dtype)
                    tl.store(split_counts + index, fragment_count, mask=mask)


@triton.jit
def _fragment_forward_merge(
    output,
    counts,
    partials,
    features,
    boundaries,
    tile_edges: tl.constexpr,
    block_features: tl.constexpr,
    block_parts: tl.constexpr,
    use_float64: tl.constexpr,
    wide_counts: tl.constexpr,
    counts_by_start: tl.constexpr = False,
    sum_values: tl.constexpr = False,
):
    count_dtype: tl.constexpr = (tl.int64 if wide_counts else tl.int32) if counts is not None else None
    partial_counts = _count_pointer(partials, boundaries, features, count_dtype) if counts is not None else None
    bucket = tl.program_id(0).to(tl.int64)
    row, start, stop = _read_boundary(partials, bucket, boundaries, features)
    if row >= 0 and start // tile_edges == bucket:
        columns = feature_tile_id() * block_features + tl.arange(0, block_features)
        parts = (stop - start) // tile_edges
        reduced, count = _merge_partials(
            partials,
            bucket + tl.arange(0, 1),
            parts + tl.arange(0, 1),
            columns,
            features,
            1,
            block_features,
            block_parts,
            use_float64,
            partial_counts,
            count_dtype,
            sum_values,
        )
        index = row * features + columns[None, :]
        mask = (columns < features)[None, :]
        tl.store(output + index, reduced, mask=mask)
        if counts is not None:
            count_row = start if counts_by_start else row
            tl.store(counts + count_row * features + columns[None, :], count, mask=mask)


@triton.jit
def _write_backward(
    values,
    maxima,
    upstream,
    output,
    counts,
    row,
    count_row,
    begin,
    end,
    active,
    columns,
    features,
    block_edges: tl.constexpr,
    use_float64: tl.constexpr,
    values_layout: tl.constexpr,
    upstream_layout: tl.constexpr,
):
    work: tl.constexpr = tl.float64 if use_float64 else tl.float32
    extent = tl.max(end - begin, 0)
    if extent > 0:
        mask = active[:, None] & (columns < features)[None, :]
        index = row[:, None] * features + columns[None, :]
        gradient = load_csr_features(upstream, row[:, None], columns[None, :], features, mask, 0, work, upstream_layout)
        if counts is not None:
            maximum = tl.load(maxima + index, mask=mask, other=0).to(work)
            count_index = count_row[:, None] * features + columns[None, :]
            count = tl.load(counts + count_index, mask=mask, other=0).to(work)
            gradient /= tl.maximum(count, 1)
        lanes = tl.arange(0, block_edges).to(tl.int64)
        for step in range(0, extent, block_edges):
            edge = begin[:, None] + step + lanes[None, :]
            element_index = edge[:, :, None] * features + columns[None, None, :]
            live = (edge < end[:, None])[:, :, None] & (columns < features)[None, None, :]
            if counts is not None:
                value = load_csr_features(
                    values, edge[:, :, None], columns[None, None, :], features, live, 0, work, values_layout
                )
                matches = _matches_maximum(value, maximum[:, None, :])
                result = tl.where(matches, gradient[:, None, :], 0)
            else:
                result = gradient[:, None, :]
            tl.store(output + element_index, result, mask=live)


@triton.jit
def _fragment_backward(
    values,
    offsets,
    maxima,
    upstream,
    output,
    counts,
    edges,
    rows,
    features,
    boundaries,
    groups,
    tile_edges: tl.constexpr,
    search_steps: tl.constexpr,
    pack: tl.constexpr,
    block_edges: tl.constexpr,
    block_features: tl.constexpr,
    use_float64: tl.constexpr,
    values_layout: tl.constexpr,
    upstream_layout: tl.constexpr,
    offset_stride: tl.constexpr,
    offsets_negative: tl.constexpr,
    first_tile: tl.constexpr,
    grid_stride: tl.constexpr = False,
    group_tile: tl.constexpr = 1,
    counts_by_start: tl.constexpr = False,
):
    first_slot = tl.program_id(0).to(tl.int64) * group_tile
    stride = tl.num_programs(0).to(tl.int64) * group_tile
    slots = groups + boundaries
    tiles = 1 if not grid_stride else (slots - first_slot - 1) // stride + 1
    for step in range(tiles):
        first = first_slot + step * stride
        count = 1
        if group_tile > 1:
            last = tl.minimum(first + group_tile, slots)
            count = last - first
            if last <= groups:
                first_row = first * pack
                last_row = tl.minimum(last * pack, rows)
                active = tl.load(offsets + first_row * offset_stride) != tl.load(offsets + last_row * offset_stride)
                boundary = (first == 0) | (last == groups)
                count = tl.where(active, last - first, boundary.to(tl.int64))
                first = tl.where(~active & (last == groups), groups - 1, first)
        for group_index in range(count):
            work = first + group_index
            columns = (first_tile + feature_tile_id()) * block_features + tl.arange(0, block_features)
            if work < groups:
                row = work * pack + tl.arange(0, pack)
                start, stop = row_interval(offsets, row, rows, edges, offset_stride, offsets_negative)
                _write_backward(
                    values,
                    maxima,
                    upstream,
                    output,
                    counts,
                    row,
                    start if counts_by_start else row,
                    start,
                    _fragment_end(stop, start, tile_edges),
                    start < stop,
                    columns,
                    features,
                    block_edges,
                    use_float64,
                    values_layout,
                    upstream_layout,
                )
                lanes = tl.arange(0, block_edges).to(tl.int64)
                if work == 0:
                    _clear_uncovered_edges(
                        offsets,
                        output,
                        edges,
                        rows,
                        features,
                        0,
                        0,
                        1,
                        columns,
                        lanes,
                        block_edges,
                        offset_stride,
                        offsets_negative,
                    )
                if work == groups - 1 and rows > 1:
                    _clear_uncovered_edges(
                        offsets,
                        output,
                        edges,
                        rows,
                        features,
                        rows - 1,
                        0,
                        1,
                        columns,
                        lanes,
                        block_edges,
                        offset_stride,
                        offsets_negative,
                    )
            else:
                fragment_row, fragment_start, fragment_stop, begin, live = _continuation(
                    offsets, work - groups, rows, edges, tile_edges, search_steps, offset_stride, offsets_negative
                )
                if live:
                    lane = tl.arange(0, 1)
                    _write_backward(
                        values,
                        maxima,
                        upstream,
                        output,
                        counts,
                        fragment_row + lane,
                        (fragment_start if counts_by_start else fragment_row) + lane,
                        begin + lane,
                        _fragment_end(fragment_stop, begin, tile_edges) + lane,
                        tl.full((1,), True, tl.int1),
                        columns,
                        features,
                        block_edges,
                        use_float64,
                        values_layout,
                        upstream_layout,
                    )
