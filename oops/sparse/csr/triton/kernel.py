# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import triton
import triton.language as tl

from .indexing import bounded_edge_offset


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
