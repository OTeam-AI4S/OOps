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

from .indexing import load_row_offset, row_for_edge


@triton.jit
def row_interval(offsets, row, rows, edges, offset_stride: tl.constexpr):
    start = load_row_offset(offsets, row, row < rows, edges, False, offset_stride)
    stop = load_row_offset(offsets, row + 1, row < rows, edges, False, offset_stride)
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
):
    boundary = chunk * block_edges
    row_dtype: tl.constexpr = tl.int64 if search_steps > 31 else tl.int32
    row, row_start, row_stop, covered = row_for_edge(
        offsets, boundary, rows, edges, False, offset_stride, search_steps, row_dtype
    )
    fragment_start = relative_fragment_start(row_start, chunk, block_edges)
    live = covered & (row_start < boundary) & (fragment_start < row_stop)
    if return_row:
        return row, row_start, row_stop, fragment_start, live
    else:
        return row_start, row_stop, fragment_start, live
