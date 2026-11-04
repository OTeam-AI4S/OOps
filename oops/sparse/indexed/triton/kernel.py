# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import triton
import triton.language as tl

from oops.core.triton import negate_float_bits

from .layout import _feature_offset


@triton.jit
def _max_int32(left, right):
    return tl.maximum(left, right)


@triton.jit
def _load_rows(pointer, source, feature, live, width, layout: tl.constexpr):
    if layout is None:
        offset = source * width + feature
    else:
        shape: tl.constexpr = layout[0]
        strides: tl.constexpr = layout[1]
        offset = source * strides[0] + _feature_offset(feature, shape, strides)
    result = tl.load(pointer + offset, live, 0)
    if layout is not None:
        if layout[2]:
            result = negate_float_bits(result)
    return result


@triton.jit(do_not_specialize=("edges", "features", "size"))
def _gather(
    values,
    indices,
    output,
    coefficients,
    edges,
    size,
    features,
    channels: tl.constexpr,
    value_layout: tl.constexpr,
    coefficient_layout: tl.constexpr,
    index_stride: tl.constexpr,
    even_features: tl.constexpr,
    index_int32: tl.constexpr,
    block_rows: tl.constexpr,
    block_features: tl.constexpr,
):
    index_type: tl.constexpr = tl.int32 if index_int32 else tl.int64
    edges_index = edges.to(index_type)
    features_index = features.to(index_type)
    width = features.to(tl.int64)
    if even_features:
        width = tl.multiple_of(width, block_features)
    row_lane = tl.arange(0, block_rows).to(index_type)
    feature_lane = tl.arange(0, block_features).to(index_type)
    feature_tiles = tl.cdiv(features_index, block_features)
    programs = tl.cdiv(edges_index, block_rows) * feature_tiles
    for program in range(tl.program_id(0).to(index_type), programs, tl.num_programs(0).to(index_type)):
        row = ((program // feature_tiles) * block_rows + row_lane).to(tl.int64)
        feature = ((program % feature_tiles) * block_features + feature_lane).to(tl.int64)
        live = row < edges_index
        source = tl.load(indices + row * index_stride, live, 0).to(tl.int64)
        if coefficients is not None:
            source = tl.minimum(tl.maximum(source, 0), size - 1)
        active = live[:, None] if even_features else (live[:, None] & (feature[None, :] < width))
        value = _load_rows(values, source[:, None], feature[None, :], active, width, value_layout)
        if coefficients is not None:
            work: tl.constexpr = tl.float64 if values.dtype.element_ty == tl.float64 else tl.float32
            weight = _load_rows(
                coefficients, row[:, None], feature[None, :] // channels, active, width // channels, coefficient_layout
            )
            value = value.to(work) * weight.to(work)
        tl.store(output + row[:, None] * width + feature[None, :], value, active)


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


@triton.jit
def _load_values(
    values,
    coefficients,
    factors,
    products,
    source,
    destination,
    row_live,
    feature,
    feature_start,
    features,
    channels: tl.constexpr,
    value_layout: tl.constexpr,
    coefficient_layout: tl.constexpr,
    factor_layout: tl.constexpr,
    block_features: tl.constexpr,
    even_features: tl.constexpr,
):
    work: tl.constexpr = tl.float64 if values.dtype.element_ty == tl.float64 else tl.float32
    live = row_live if even_features else row_live & (feature < features)
    payload = _load_rows(values, source, feature, live, features, value_layout).to(work)
    if coefficients is not None:
        if channels % block_features == 0:
            weight = _load_rows(
                coefficients, source, feature_start // channels, row_live, features // channels, coefficient_layout
            ).to(work)
        else:
            weight = _load_rows(
                coefficients, source, feature // channels, live, features // channels, coefficient_layout
            ).to(work)
        if products is not None:
            # The permutation visits each source once, so its other product
            # can be written directly while the coefficient is live.
            factor = _load_rows(factors, destination, feature, feature < features, features, factor_layout).to(work)
            tl.store(products + source * features + feature, factor * weight, live)
        payload *= weight
    return payload


@triton.jit(do_not_specialize=("edges", "size", "features", "programs", "feature_groups"))
def _prepare_runs(
    keys,
    order,
    values,
    coefficients,
    factors,
    products,
    ranges,
    partial,
    edges,
    size,
    features,
    programs,
    feature_groups,
    key_stride: tl.constexpr,
    channels: tl.constexpr,
    value_layout: tl.constexpr,
    coefficient_layout: tl.constexpr,
    factor_layout: tl.constexpr,
    block_edges: tl.constexpr,
    block_features: tl.constexpr,
    even_features: tl.constexpr,
):
    # A sorted run owns its [start, end) pair. Aligned full chunks entirely
    # inside a run can be reduced independently, even for a single hot key.
    edges = edges.to(tl.int64)
    size = size.to(tl.int64)
    features = features.to(tl.int64)
    if even_features:
        features = tl.multiple_of(features, block_features)
    feature_groups = feature_groups.to(tl.int64)
    for program in range(tl.program_id(0).to(tl.int64), programs, tl.num_programs(0)):
        chunk = program // feature_groups
        feature_tile = program % feature_groups
        start = chunk * block_edges
        stop = start + block_edges
        pos = start + tl.arange(0, block_edges)
        if feature_tile == 0:
            key = tl.load(keys + pos * key_stride, pos < edges, -1).to(tl.int64)
            prev = tl.load(keys + (pos - 1) * key_stride, (pos > 0) & (pos < edges), -1)
            following = tl.load(keys + (pos + 1) * key_stride, pos + 1 < edges, -1)
            valid = (key >= 0) & (key < size)
            tl.store(ranges + key, pos, valid & (prev != key))
            tl.store(ranges + size + key, pos + 1, valid & (following != key))

        left = tl.load(keys + start * key_stride)
        right = tl.load(keys + (stop - 1) * key_stride, stop <= edges, -1)
        if (stop <= edges) & (left == right) & (left >= 0) & (left < size):
            if order is not None:
                source = tl.load(order + pos).to(tl.int64)
            else:
                source = pos
            for col in range(feature_tile * block_features, features, feature_groups * block_features):
                feature = col + tl.arange(0, block_features)
                payload = _load_values(
                    values,
                    coefficients,
                    factors,
                    products,
                    source[:, None],
                    left.to(tl.int64),
                    pos[:, None] < edges,
                    feature[None, :],
                    col,
                    features,
                    channels,
                    value_layout,
                    coefficient_layout,
                    factor_layout,
                    block_features,
                    even_features,
                )
                tl.store(partial + chunk * features + feature, tl.sum(payload, 0), feature < features)


@triton.jit(do_not_specialize=("size", "features", "programs"))
def _reduce_runs(
    ranges,
    order,
    values,
    coefficients,
    factors,
    products,
    base,
    partial,
    output,
    size,
    features,
    programs,
    channels: tl.constexpr,
    value_layout: tl.constexpr,
    coefficient_layout: tl.constexpr,
    factor_layout: tl.constexpr,
    base_layout: tl.constexpr,
    chunk_edges: tl.constexpr,
    block_rows: tl.constexpr,
    block_edges: tl.constexpr,
    block_features: tl.constexpr,
    even_features: tl.constexpr,
):
    work: tl.constexpr = tl.float64 if values.dtype.element_ty == tl.float64 else tl.float32
    size = size.to(tl.int64)
    features = features.to(tl.int64)
    if even_features:
        features = tl.multiple_of(features, block_features)
    feature_tiles = tl.cdiv(features, block_features)
    for program in range(tl.program_id(0).to(tl.int64), programs, tl.num_programs(0)):
        row = (program // feature_tiles) * block_rows + tl.arange(0, block_rows)
        col = (program % feature_tiles) * block_features
        feature = col + tl.arange(0, block_features)
        first = tl.load(ranges + row, row < size, 0).to(tl.int64)
        end = tl.load(ranges + size + row, row < size, 0).to(tl.int64)
        first_chunk = tl.cdiv(first, chunk_edges)
        chunks = tl.maximum(end // chunk_edges - first_chunk, 0)
        # Concatenate the two ends of the run, skipping the full chunks.
        remaining = end - first - chunks * chunk_edges
        chunk_start = first_chunk[:, None]
        chunk_count = chunks[:, None]
        acc = tl.full((block_rows, block_edges, block_features), 0, work)
        lane = tl.arange(0, block_edges)
        for step in range(0, tl.max(remaining, 0), block_edges):
            edge = step + lane
            live = edge[None, :] < remaining[:, None]
            pos = first[:, None] + edge[None, :]
            pos += tl.where(pos >= chunk_start * chunk_edges, chunk_count * chunk_edges, 0)
            if order is not None:
                source = tl.load(order + pos, live, 0).to(tl.int64)
            else:
                source = pos
            acc += _load_values(
                values,
                coefficients,
                factors,
                products,
                source[:, :, None],
                tl.minimum(row, size - 1)[:, None, None],
                live[:, :, None],
                feature[None, None, :],
                col,
                features,
                channels,
                value_layout,
                coefficient_layout,
                factor_layout,
                block_features,
                even_features,
            )
        for step in tl.range(0, tl.max(chunks, 0), block_edges, loop_unroll_factor=4):
            part = step + lane
            live = part[None, :] < chunk_count
            slot = chunk_start + part[None, :]
            acc += tl.load(
                partial + slot[:, :, None] * features + feature[None, None, :],
                live[:, :, None] & (feature[None, None, :] < features),
                0,
            )
        total = tl.sum(acc, 1)
        active = row[:, None] < size
        if not even_features:
            active &= feature[None, :] < features
        if base is not None:
            original = _load_rows(base, row[:, None], feature[None, :], active, features, base_layout)
            total = tl.where((end > first)[:, None], (original.to(work) + total).to(original.dtype), original)
        tl.store(output + row[:, None] * features + feature[None, :], total, active)
