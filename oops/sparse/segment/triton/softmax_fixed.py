# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from dataclasses import dataclass
from functools import lru_cache

import torch
import triton
import triton.language as tl

from oops.core.triton import decode_runtime_index, feature_tile_id
from oops.runtime import CUDA_MAX_GRID_X, unsupported
from oops.runtime.cuda import MAX_FEATURE_TILES, feature_grid

from ...csr.triton.fragments import relative_continuation, row_interval
from ...csr.triton.indexing import bounded_edge_offset
from .kernel import (
    _clear_uncovered_edges,
    _load_affine,
    _softmax_online_statistics,
)


@triton.jit
def _runtime_field(layout, index: tl.constexpr):
    return decode_runtime_index(layout[2 * index], layout[2 * index + 1])


@triton.jit
def _affine_column_address(columns, layout):
    row_stride = _runtime_field(layout, 0)
    return row_stride, columns.to(tl.int64) * _runtime_field(layout, 1)


@triton.jit
def _read_row(
    statistics,
    pivots,
    upstream,
    row,
    columns,
    features,
    broadcast_upstream: tl.constexpr,
    upstream_address,
    upstream_negative: tl.constexpr,
):
    address = (2 * row) * features + columns
    maximum = tl.load(statistics + address, columns < features, 0)
    mass = tl.load(statistics + address + features, columns < features, 0)
    dominant = (mass == 1) & (columns < features)
    if broadcast_upstream:
        center = tl.where(dominant, tl.load(upstream).to(maximum.dtype), 0)
    else:
        pivot = tl.load(pivots + row * features + columns, dominant, 0)
        if upstream_address is None:
            center = tl.load(upstream + pivot * features + columns, dominant, 0).to(maximum.dtype)
        else:
            center = _load_affine(upstream, pivot, upstream_address, dominant, 0.0, maximum.dtype, upstream_negative)
    return maximum, 1.0 / mass, center


@triton.jit
def _partial_dot(
    values,
    upstream,
    start,
    end,
    columns,
    features,
    maximum,
    inverse,
    center,
    work: tl.constexpr,
    block_edges: tl.constexpr,
    block_features: tl.constexpr,
    values_address,
    upstream_address,
    values_negative: tl.constexpr,
    upstream_negative: tl.constexpr,
    broadcast_upstream: tl.constexpr = False,
    broadcast_logits: tl.constexpr = False,
):
    offsets = tl.arange(0, block_edges).to(tl.int64)
    accumulator = tl.full((block_edges, block_features), 0, work)
    centered = tl.full((block_edges, block_features), 0, work)
    p = tl.full((block_edges, block_features), 0, work)
    if broadcast_logits:
        shared = tl.load(values + columns, columns < features, -float("inf")).to(work)
    if broadcast_upstream:
        scalar = tl.load(upstream).to(work)
    for begin in range(start, end, block_edges):
        edges = begin + offsets
        if values_address is None or upstream_address is None:
            index = edges[:, None] * features + columns[None, :]
        live = (edges < end)[:, None] & (columns < features)[None, :]
        if broadcast_logits:
            shifted = tl.where(live, shared[None, :], -float("inf")) - maximum[None, :]
        elif values_address is None:
            shifted = tl.load(values + index, live, other=-float("inf")).to(work) - maximum[None, :]
        else:
            loaded = _load_affine(values, edges[:, None], values_address, live, -float("inf"), work, values_negative)
            shifted = loaded - maximum[None, :]
        p = tl.exp(shifted) * inverse[None, :]
        if broadcast_upstream:
            g = tl.where(live, scalar, 0)
        elif upstream_address is None:
            g = tl.load(upstream + index, live, other=0).to(work)
        else:
            g = _load_affine(upstream, edges[:, None], upstream_address, live, 0.0, work, upstream_negative)
        centered = g - center[None, :]
        accumulator += tl.where(live, p * centered, 0)
    return tl.sum(accumulator, 0), centered, p


@triton.jit
def _folded_end(start, stop, tile_edges: tl.constexpr):
    return tl.where(stop - start >= 2 * tile_edges, start + tile_edges, stop)


@triton.jit
def _apply(
    values,
    upstream,
    output,
    start,
    stop,
    columns,
    features,
    row,
    pivots,
    maximum,
    inverse,
    center,
    total,
    backward: tl.constexpr,
    block_edges: tl.constexpr,
    broadcast_upstream: tl.constexpr,
    broadcast_logits: tl.constexpr,
    values_address,
    upstream_address,
    values_negative: tl.constexpr,
    upstream_negative: tl.constexpr,
    tail_values=None,
    tail_weights=None,
):
    lanes = tl.arange(0, block_edges).to(tl.int64)
    if broadcast_logits:
        shared = tl.load(values + columns, columns < features, 0).to(total.dtype)
    if backward and broadcast_upstream:
        scalar = tl.load(upstream).to(total.dtype)
    if pivots is not None and not backward:
        dominant = (total == 1) & (columns < features)
        save_pivot = tl.max(dominant.to(tl.int32), 0) != 0
    # The final tile already used the completed row maximum. Reuse its
    # weights and centered adjoints instead of loading it a second time.
    if tail_weights is not None:
        tail = start + ((stop - start - 1) // block_edges) * block_edges
        tail_edges = tail + lanes
        tail_live = (tail_edges < stop)[:, None] & (columns < features)[None, :]
        if backward:
            tail_result = tail_weights * (tail_values - total[None, :])
        else:
            tail_result = tail_weights / total[None, :]
            if pivots is not None and save_pivot:
                matched = tail_live & (tail_values == maximum[None, :])
                pivot = tl.min(tl.where(matched, tail_edges[:, None], stop), 0)
                tl.store(pivots + row * features + columns, pivot, dominant & (pivot < stop))
        tl.store(output + tail_edges[:, None] * features + columns[None, :], tail_result, tail_live)
        stop = tail
    for begin in range(start, stop, block_edges):
        edges = begin + lanes
        if values_address is None or (backward and upstream_address is None):
            index = edges[:, None] * features + columns[None, :]
        live = (edges < stop)[:, None] & (columns < features)[None, :]
        if broadcast_logits:
            value = tl.where(live, shared[None, :], 0)
        elif values_address is None:
            value = tl.load(values + index, live, other=0).to(total.dtype)
        else:
            value = _load_affine(values, edges[:, None], values_address, live, 0.0, total.dtype, values_negative)
        if backward:
            if broadcast_upstream:
                g = tl.where(live, scalar, 0)
            elif upstream_address is None:
                g = tl.load(upstream + index, live, other=0).to(total.dtype)
            else:
                g = _load_affine(upstream, edges[:, None], upstream_address, live, 0.0, total.dtype, upstream_negative)
            shifted = value - maximum[None, :]
            p = tl.exp(shifted) * inverse[None, :]
            result = p * ((g - center[None, :]) - total[None, :])
        else:
            result = tl.exp(value - maximum[None, :]) / total[None, :]
            if pivots is not None and save_pivot:
                pivot = tl.min(tl.where(live & (value == maximum[None, :]), edges[:, None], stop), 0)
                tl.store(pivots + row * features + columns, pivot, dominant & (pivot < stop))
        if values_address is None or (backward and upstream_address is None):
            tl.store(output + index, result, live)
        else:
            tl.store(output + edges[:, None] * features + columns[None, :], result, live)


@triton.jit(
    do_not_specialize=("values_layout", "upstream_layout"),
    do_not_specialize_on_alignment=("values_layout", "upstream_layout"),
)
def _stats(
    values,
    upstream,
    output,
    offsets,
    partial,
    statistics,
    pivots,
    edges,
    rows,
    features,
    boundaries,
    tile_edges: tl.constexpr,
    search_steps: tl.constexpr,
    use_float64: tl.constexpr,
    backward: tl.constexpr,
    block_edges: tl.constexpr,
    block_features: tl.constexpr,
    row_tile: tl.constexpr = 1,
    stats_by_start: tl.constexpr = False,
    broadcast_upstream: tl.constexpr = False,
    broadcast_logits: tl.constexpr = False,
    values_layout=None,
    upstream_layout=None,
    values_negative: tl.constexpr = False,
    upstream_negative: tl.constexpr = False,
):
    pitched: tl.constexpr = values_layout is not None or upstream_layout is not None
    values_address = None
    upstream_address = None
    if pitched:
        feature_tile = feature_tile_id()
        columns = feature_tile * block_features + tl.arange(0, block_features)
        if values_layout is not None:
            values_address = _affine_column_address(columns, values_layout)
        if backward and upstream_layout is not None:
            upstream_address = _affine_column_address(columns, upstream_layout)
    total_slots = rows + boundaries
    first_slot = tl.program_id(0).to(tl.int64) * row_tile
    stride = tl.num_programs(0).to(tl.int64) * row_tile
    tiles = 1 if row_tile == 1 else (total_slots - first_slot - 1) // stride + 1
    for step in range(tiles):
        first = first_slot + step * stride
        count = 1
        if row_tile > 1:
            stop = tl.minimum(first + row_tile, total_slots)
            count = stop - first
            if stop <= rows:
                begin_edge = bounded_edge_offset(tl.load(offsets + first), edges)
                end_edge = bounded_edge_offset(tl.load(offsets + stop), edges)
                active = begin_edge < end_edge
                boundary = (first == 0) | (stop == rows)
                count = tl.where(active, stop - first, boundary.to(tl.int64))
                first = tl.where(~active & (stop == rows), rows - 1, first)
        for row_index in range(count):
            slot = first + row_index
            if not pitched:
                feature_tile = feature_tile_id()
                columns = feature_tile * block_features + tl.arange(0, block_features)
            lanes = tl.arange(0, block_edges).to(tl.int64)
            work: tl.constexpr = tl.float64 if use_float64 else tl.float32
            stats_fields: tl.constexpr = 1 if backward else 2
            if slot < rows:
                row = slot
                start, stop = row_interval(offsets, slot, rows, edges, 1)
                begin = start
                active = start < stop
                split = stop - start >= 2 * tile_edges
                statistic_slot = 2 * (start // tile_edges)
                _clear_uncovered_edges(offsets, output, edges, rows, features, slot, 0, 1, columns, lanes, block_edges)
            else:
                bucket = slot - rows + 1
                row, start, stop, begin, covered = relative_continuation(
                    offsets, bucket, rows, edges, 1, search_steps, tile_edges, return_row=True
                )
                row = row.to(tl.int64)
                active = covered & (stop - begin >= tile_edges)
                split = True
                statistic_slot = 2 * bucket + 1
                if feature_tile == 0:
                    descriptors = (partial + 2 * (boundaries + 1) * features * stats_fields).to(
                        tl.pointer_type(tl.int64)
                    )
                    tl.store(descriptors + 3 * (bucket - 1), tl.where(active, start, -1))
                    tl.store(descriptors + 3 * (bucket - 1) + 1, stop, mask=active)
                    tl.store(descriptors + 3 * (bucket - 1) + 2, row, mask=active)
            if active:
                record = start if stats_by_start else row
                end = _folded_end(begin, stop, tile_edges)
                inverse, center = None, None
                if backward:
                    maximum, inverse, center = _read_row(
                        statistics,
                        pivots,
                        upstream,
                        record,
                        columns,
                        features,
                        broadcast_upstream,
                        upstream_address,
                        upstream_negative,
                    )
                    total, tail_values, tail_weights = _partial_dot(
                        values,
                        upstream,
                        begin,
                        end,
                        columns,
                        features,
                        maximum,
                        inverse,
                        center,
                        work,
                        block_edges,
                        block_features,
                        values_address,
                        upstream_address,
                        values_negative,
                        upstream_negative,
                        broadcast_upstream=broadcast_upstream,
                        broadcast_logits=broadcast_logits,
                    )
                else:
                    maximum, total, tail_values, tail_weights = _softmax_online_statistics(
                        values,
                        begin,
                        end,
                        features,
                        columns,
                        lanes,
                        use_float64,
                        block_features,
                        block_edges,
                        broadcast_logits,
                        values_address,
                        values_negative,
                    )
                if split:
                    index = statistic_slot * features + columns
                    if backward:
                        tl.store(partial + index, total, columns < features)
                    else:
                        tl.store(partial + stats_fields * index, maximum, columns < features)
                        tl.store(partial + stats_fields * index + 1, total, columns < features)
                else:
                    if not backward and statistics is not None:
                        tl.store(statistics + 2 * record * features + columns, maximum, columns < features)
                        tl.store(statistics + (2 * record + 1) * features + columns, total, columns < features)
                    _apply(
                        values,
                        upstream,
                        output,
                        begin,
                        end,
                        columns,
                        features,
                        record,
                        pivots,
                        maximum,
                        inverse,
                        center,
                        total,
                        backward,
                        block_edges,
                        broadcast_upstream,
                        broadcast_logits,
                        values_address,
                        upstream_address,
                        values_negative,
                        upstream_negative,
                        tail_values,
                        tail_weights,
                    )


@triton.jit
def _load_descriptor(descriptor, bucket, cap):
    live = (bucket > 0) & (bucket <= cap)
    start = tl.load(descriptor + 3 * (bucket - 1), live, other=-1)
    stop = tl.load(descriptor + 3 * (bucket - 1) + 1, live & (start >= 0), other=-1)
    row = tl.load(descriptor + 3 * (bucket - 1) + 2, live & (start >= 0), other=0)
    return start, stop, row


@triton.jit
def _write_fragment(
    values,
    upstream,
    output,
    partial,
    statistics,
    pivots,
    bucket,
    start,
    stop,
    row,
    columns,
    features,
    tile_edges: tl.constexpr,
    block_parts: tl.constexpr,
    backward: tl.constexpr,
    block_edges: tl.constexpr,
    broadcast_upstream: tl.constexpr,
    broadcast_logits: tl.constexpr,
    values_address,
    upstream_address,
    values_negative: tl.constexpr,
    upstream_negative: tl.constexpr,
):
    initial_bucket = start // tile_edges
    part_count = (stop - start) // tile_edges
    parts = tl.arange(0, block_parts).to(tl.int64)
    part_slots = (initial_bucket + parts) * 2 + (parts != 0).to(tl.int64)
    live = (parts < part_count)[:, None] & (columns < features)[None, :]
    partial_index = part_slots[:, None] * features + columns[None, :]
    inverse, center = None, None
    if backward:
        dots = tl.load(partial + partial_index, live, other=0)
        total = tl.sum(dots, 0)
        maximum, inverse, center = _read_row(
            statistics,
            pivots,
            upstream,
            row,
            columns,
            features,
            broadcast_upstream,
            upstream_address,
            upstream_negative,
        )
    else:
        maxima = tl.load(partial + partial_index * 2, live, other=-float("inf"))
        sums = tl.load(partial + partial_index * 2 + 1, live, other=0)
        maximum = tl.max(maxima, 0)
        safe_maximum = tl.where(maximum == -float("inf"), 0, maximum)
        total = tl.sum(tl.where(live, tl.exp(maxima - safe_maximum[None, :]) * sums, 0), 0)
        if statistics is not None:
            primary = (bucket == initial_bucket) & (columns < features)
            tl.store(statistics + 2 * row * features + columns, maximum, primary)
            tl.store(statistics + (2 * row + 1) * features + columns, total, primary)
    fragment_start = start + (bucket - initial_bucket) * tile_edges
    fragment_end = _folded_end(fragment_start, stop, tile_edges)
    _apply(
        values,
        upstream,
        output,
        fragment_start,
        fragment_end,
        columns,
        features,
        row,
        pivots,
        maximum,
        inverse,
        center,
        total,
        backward,
        block_edges,
        broadcast_upstream,
        broadcast_logits,
        values_address,
        upstream_address,
        values_negative,
        upstream_negative,
    )


@triton.jit(
    do_not_specialize=("values_layout", "upstream_layout"),
    do_not_specialize_on_alignment=("values_layout", "upstream_layout"),
)
def _finish(
    values,
    upstream,
    output,
    partial,
    statistics,
    pivots,
    features,
    boundaries,
    tile_edges: tl.constexpr,
    block_parts: tl.constexpr,
    backward: tl.constexpr,
    block_edges: tl.constexpr,
    block_features: tl.constexpr,
    stats_by_start: tl.constexpr = False,
    broadcast_upstream: tl.constexpr = False,
    broadcast_logits: tl.constexpr = False,
    values_layout=None,
    upstream_layout=None,
    values_negative: tl.constexpr = False,
    upstream_negative: tl.constexpr = False,
):
    stats_fields: tl.constexpr = 1 if backward else 2
    descriptor = (partial + 2 * (boundaries + 1) * features * stats_fields).to(tl.pointer_type(tl.int64))
    bucket = tl.program_id(0).to(tl.int64)
    columns = feature_tile_id() * block_features + tl.arange(0, block_features)
    values_address = None if values_layout is None else _affine_column_address(columns, values_layout)
    upstream_address = (
        _affine_column_address(columns, upstream_layout) if backward and upstream_layout is not None else None
    )
    # A primary has a continuation in the next bucket by construction. Its
    # first fragment occupies the even slot and its continuation the odd slot.
    start, stop, row = _load_descriptor(descriptor, bucket + 1, boundaries)
    if start >= 0 and start // tile_edges == bucket:
        _write_fragment(
            values,
            upstream,
            output,
            partial,
            statistics,
            pivots,
            bucket,
            start,
            stop,
            start if stats_by_start else row,
            columns,
            features,
            tile_edges,
            block_parts,
            backward,
            block_edges,
            broadcast_upstream,
            broadcast_logits,
            values_address,
            upstream_address,
            values_negative,
            upstream_negative,
        )
    start, stop, row = _load_descriptor(descriptor, bucket, boundaries)
    if start >= 0:
        _write_fragment(
            values,
            upstream,
            output,
            partial,
            statistics,
            pivots,
            bucket,
            start,
            stop,
            start if stats_by_start else row,
            columns,
            features,
            tile_edges,
            block_parts,
            backward,
            block_edges,
            broadcast_upstream,
            broadcast_logits,
            values_address,
            upstream_address,
            values_negative,
            upstream_negative,
        )


@dataclass(frozen=True, slots=True)
class _Plan:
    block_edges: int
    block_features: int
    feature_tiles: int
    tile_edges: int
    boundaries: int
    block_parts: int
    warps: int


@dataclass(frozen=True, slots=True)
class SoftmaxFragmentConfig:
    min_block_features: int = 32
    backward_waves: int = 2
    minimum_waves: int = 2
    wide_tile_elements: int = 1024
    row_tile_factor: int | None = None
    max_block_features: int = 32
    short_row_edges: int = 128
    edges_per_warp: int = 1
    feature_alignment: int = 1


def _feature_grid_shape(
    edges: int, rows: int, features: int, itemsize: int, config: SoftmaxFragmentConfig
) -> tuple[int, int, int]:
    preferred_edges = min(512, triton.next_power_of_2(triton.cdiv(edges, rows)))
    # Half inputs can use twice as many feature lanes per tile.
    feature_limit = min(config.max_block_features, 128 if itemsize == 2 else 64)
    feature_capacity = max(config.min_block_features, 32 * feature_limit // preferred_edges)
    block_features = min(feature_limit, feature_capacity, triton.next_power_of_2(features))
    return preferred_edges, block_features, triton.cdiv(features, block_features)


@lru_cache(maxsize=256)
def _plan(edges, rows, features, itemsize, multiprocessors, config, stats_fields, fragment_waves):
    preferred_edges, block_features, feature_tiles = _feature_grid_shape(edges, rows, features, itemsize, config)
    # Wider tiles amortize the per-channel row statistics on long rows.
    # The forward pass keeps both a maximum and a mass per channel.
    tile_elements = 1024
    if preferred_edges > 32 * stats_fields and config.wide_tile_elements > tile_elements:
        tile_elements = config.wide_tile_elements
        width = min(config.max_block_features, 128 if itemsize == 2 else 64)
        block_features = min(width, triton.next_power_of_2(features))
        feature_tiles = triton.cdiv(features, block_features)
    block_edges = min(triton.next_power_of_2(edges), max(config.short_row_edges, preferred_edges // 4))
    block_edges = min(block_edges, tile_elements // block_features)
    if config.row_tile_factor is not None:
        block_edges = min(block_edges, max(8, preferred_edges * config.row_tile_factor))
    statistic_bucket_bytes = 2 * stats_fields * features * max(4, itemsize)
    minimum_edge_steps = 8
    # Each row already has a primary tile. Extra waves target the remaining work.
    extra_tiles = max(0, edges // (minimum_edge_steps * block_edges) - rows)
    extra_waves = (fragment_waves - 2) * multiprocessors // feature_tiles
    waves = min(
        2 * multiprocessors,
        max(
            config.minimum_waves * multiprocessors // feature_tiles,
            2 * multiprocessors // feature_tiles + min(extra_tiles, extra_waves),
        ),
    )
    capacity = min(
        max(0, CUDA_MAX_GRID_X - rows),
        max(0, ((16 << 20) - statistic_bucket_bytes) // (statistic_bucket_bytes + 24)),
        max(1, waves),
        max(2048, 32 * config.max_block_features) // block_features - 1,
    )
    tile_edges = block_edges * max(minimum_edge_steps, triton.cdiv(edges, (capacity + 1) * block_edges))
    boundaries = max(1, edges // tile_edges - 1)
    # The smaller warp count relies on consecutive rows retaining alignment.
    aligned = features % config.feature_alignment == 0
    edges_per_warp = config.edges_per_warp if itemsize == 2 and aligned else 1
    return _Plan(
        block_edges,
        block_features,
        feature_tiles,
        tile_edges,
        boundaries,
        triton.next_power_of_2(boundaries + 1),
        min(
            4,
            max(2, block_edges // edges_per_warp, block_edges * block_features // 512),
            max(1, block_edges * block_features // 32),
        ),
    )


def _launch(
    values,
    upstream,
    output,
    offsets,
    rows,
    features,
    multiprocessors,
    config,
    *,
    backward,
    broadcast_upstream=False,
    values_layout=None,
    upstream_layout=None,
    statistics=None,
    pivots=None,
):
    edges = values.shape[0]
    broadcast_logits = edges > 1 and values.stride(0) == 0
    values_negative = values_layout is not None and values.is_neg()
    upstream_negative = upstream_layout is not None and upstream.is_neg()
    dtype = torch.float64 if values.dtype == torch.float64 else torch.float32
    stats_fields = 1 if backward else 2
    plan = _plan(
        edges,
        rows,
        features,
        values.element_size(),
        multiprocessors,
        config,
        stats_fields,
        config.backward_waves if backward else 2,
    )
    if plan.feature_tiles > MAX_FEATURE_TILES:
        raise unsupported("segment_softmax_csr", "feature grid exceeds CUDA launch limits")
    boundaries = plan.boundaries
    elements = 2 * (boundaries + 1) * stats_fields * features
    elements += 24 * boundaries // dtype.itemsize
    partial = torch.empty((elements,), device=values.device, dtype=dtype)
    record_options = {"stats_by_start": True} if statistics is not None and edges < rows else {}
    launch_options = record_options
    programs = rows + boundaries
    if programs > CUDA_MAX_GRID_X:
        row_tile = 4096
        programs = min(CUDA_MAX_GRID_X, triton.cdiv(programs, row_tile))
        launch_options = {**record_options, "row_tile": row_tile}
    _stats.run(
        values,
        upstream,
        output,
        offsets,
        partial,
        statistics,
        pivots,
        edges,
        rows,
        features,
        boundaries,
        plan.tile_edges,
        rows.bit_length(),
        dtype == torch.float64,
        backward,
        plan.block_edges,
        plan.block_features,
        num_warps=plan.warps,
        enable_fp_fusion=not backward,
        grid=feature_grid(programs, plan.feature_tiles),
        warmup=False,
        broadcast_upstream=broadcast_upstream,
        broadcast_logits=broadcast_logits,
        values_layout=values_layout,
        upstream_layout=upstream_layout,
        values_negative=values_negative,
        upstream_negative=upstream_negative,
        **launch_options,
    )
    _finish.run(
        values,
        upstream,
        output,
        partial,
        statistics,
        pivots,
        features,
        boundaries,
        plan.tile_edges,
        plan.block_parts,
        backward,
        plan.block_edges,
        plan.block_features,
        num_warps=plan.warps,
        enable_fp_fusion=not backward,
        grid=feature_grid(boundaries + 1, plan.feature_tiles),
        warmup=False,
        broadcast_upstream=broadcast_upstream,
        broadcast_logits=broadcast_logits,
        values_layout=values_layout,
        upstream_layout=upstream_layout,
        values_negative=values_negative,
        upstream_negative=upstream_negative,
        **record_options,
    )
