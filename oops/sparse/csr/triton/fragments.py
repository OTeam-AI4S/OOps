# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import triton
import triton.language as tl

from .indexing import load_row_offset, row_for_edge


@triton.jit
def row_interval(offsets, row, rows, edges, offset_stride: tl.constexpr, negative: tl.constexpr = False):
    start = load_row_offset(offsets, row, row < rows, edges, negative, offset_stride)
    stop = load_row_offset(offsets, row + 1, row < rows, edges, negative, offset_stride)
    return start, stop


@triton.jit
def relative_fragment_start(row_start, chunk, block_edges: tl.constexpr):
    return row_start + (chunk - row_start // block_edges) * block_edges


@triton.jit
def relative_continuation(
    offsets,
    chunk,
    rows,
    edges,
    offset_stride: tl.constexpr,
    search_steps: tl.constexpr,
    block_edges: tl.constexpr,
    return_row: tl.constexpr = False,
    negative: tl.constexpr = False,
):
    boundary = chunk * block_edges
    row_dtype: tl.constexpr = tl.int64 if search_steps > 31 else tl.int32
    row, row_start, row_stop, covered = row_for_edge(
        offsets, boundary, rows, edges, negative, offset_stride, search_steps, row_dtype
    )
    fragment_start = relative_fragment_start(row_start, chunk, block_edges)
    live = covered & (row_start < boundary) & (fragment_start < row_stop)
    if return_row:
        return row, row_start, row_stop, fragment_start, live
    else:
        return row_start, row_stop, fragment_start, live
