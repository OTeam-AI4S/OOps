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

from ...csr.triton.indexing import bounded_edge_offset


@triton.jit
def _clear_uncovered_edges(
    offsets_ptr,
    output_ptr,
    num_edges,
    num_segments,
    features,
    segment,
    part,
    segment_parts: tl.constexpr,
    columns,
    rows,
    block_edges: tl.constexpr,
):
    if segment == 0 and part == 0:
        first = bounded_edge_offset(tl.load(offsets_ptr), num_edges)
        for begin in range(0, first, block_edges):
            edges = begin + rows
            tl.store(
                output_ptr + edges[:, None] * features + columns[None, :],
                0,
                mask=(edges < first)[:, None] & (columns < features)[None, :],
            )
    if segment == num_segments - 1 and part == segment_parts - 1:
        last = bounded_edge_offset(tl.load(offsets_ptr + num_segments), num_edges)
        for begin in range(last, num_edges, block_edges):
            edges = begin + rows
            tl.store(
                output_ptr + edges[:, None] * features + columns[None, :],
                0,
                mask=(edges < num_edges)[:, None] & (columns < features)[None, :],
            )


@triton.jit
def _softmax_online_statistics(
    logits_ptr,
    start,
    stop,
    features,
    columns,
    rows,
    use_float64: tl.constexpr,
    block_features: tl.constexpr,
    block_edges: tl.constexpr,
    broadcast_logits: tl.constexpr,
):
    maximum = tl.full((block_features,), -float("inf"), tl.float64 if use_float64 else tl.float32)
    denominator = tl.full((block_features,), 0, tl.float64 if use_float64 else tl.float32)
    if broadcast_logits:
        shared = tl.load(logits_ptr + columns, columns < features, -float("inf")).to(maximum.dtype)
    for begin in range(start, stop, block_edges):
        edges = begin + rows
        live = (edges < stop)[:, None] & (columns < features)[None, :]
        if broadcast_logits:
            logits = tl.where(live, shared[None, :], -float("inf"))
        else:
            logits = tl.load(logits_ptr + edges[:, None] * features + columns[None, :], mask=live, other=-float("inf"))
            logits = logits.to(maximum.dtype)
        next_max = tl.maximum(maximum, tl.max(logits, 0))
        safe_max = tl.where(next_max == -float("inf"), 0, next_max)
        scale = tl.exp(maximum - safe_max)
        terms = tl.where(live, tl.exp(logits - safe_max[None, :]), 0)
        denominator = denominator * scale + tl.sum(terms, 0)
        maximum = next_max
    return maximum, denominator
