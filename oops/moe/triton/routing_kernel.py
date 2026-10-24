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


@triton.jit
def _experts(
    indices,
    order,
    position,
    active,
    TOP_K: tl.constexpr,
    TOKEN_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    IDENTITY: tl.constexpr,
):
    if IDENTITY:
        assignment = position
    else:
        assignment = tl.load(order + position, active, 0).to(tl.int64)
    expert = tl.load(indices + assignment // TOP_K * TOKEN_STRIDE + assignment % TOP_K * SLOT_STRIDE, active, 0).to(
        tl.int64
    )
    return assignment, expert


@triton.jit(do_not_specialize=["assignments", "chunks"])
def _count_digits(
    indices,
    order,
    counts,
    assignments,
    chunks,
    TOP_K: tl.constexpr,
    TOKEN_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    SHIFT: tl.constexpr,
    BINS: tl.constexpr,
    BLOCK: tl.constexpr,
    IDENTITY: tl.constexpr,
):
    chunks = chunks.to(tl.int64)
    lane = tl.arange(0, BLOCK).to(tl.int64)
    position = tl.program_id(0).to(tl.int64) * BLOCK + lane
    active = position < assignments
    _, expert = _experts(indices, order, position, active, TOP_K, TOKEN_STRIDE, SLOT_STRIDE, IDENTITY)
    digit = ((expert >> SHIFT) & (BINS - 1)).to(tl.int32)
    histogram = tl.histogram(digit, BINS, mask=active).to(tl.int64)
    tl.store(counts + tl.arange(0, BINS).to(tl.int64) * chunks + tl.program_id(0), histogram)


@triton.jit(do_not_specialize=["chunks"])
def _scan_counts(
    counts,
    chunks,
    BLOCK: tl.constexpr,
):
    bin_id = tl.program_id(0).to(tl.int64)
    chunks_i64 = chunks.to(tl.int64)
    row_ptr = counts + bin_id * chunks_i64
    carry = tl.full((), 0, tl.int64)
    lanes = tl.arange(0, BLOCK).to(tl.int64)
    for start in range(0, chunks_i64, BLOCK):
        cols = tl.cast(start, tl.int64) + lanes
        active = cols < chunks_i64
        vals = tl.load(row_ptr + cols, active, other=0).to(tl.int64)
        scanned = tl.cumsum(vals, 0) + carry
        tl.store(row_ptr + cols, scanned, active)
        carry += tl.sum(vals, 0)


@triton.jit(do_not_specialize=["assignments", "chunks", "key_experts"])
def _scatter_digits(
    indices,
    input_order,
    prefix,
    output_order,
    inverse,
    assignments,
    chunks,
    TOP_K: tl.constexpr,
    TOKEN_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    SHIFT: tl.constexpr,
    BINS: tl.constexpr,
    BLOCK: tl.constexpr,
    IDENTITY: tl.constexpr,
    FINAL: tl.constexpr,
    WRITE_ORDER: tl.constexpr = True,
    WRITE_KEYS: tl.constexpr = False,
    sorted_keys=None,
    key_experts=0,
):
    chunks = chunks.to(tl.int64)
    chunk = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, BLOCK)
    position = chunk * BLOCK + lane.to(tl.int64)
    active = position < assignments
    assignment, expert = _experts(indices, input_order, position, active, TOP_K, TOKEN_STRIDE, SLOT_STRIDE, IDENTITY)
    digit = ((expert >> SHIFT) & (BINS - 1)).to(tl.uint32)
    # Local positions make the bounded digit sort stable.
    key = tl.sort(tl.where(active, digit * BLOCK + lane.to(tl.uint32), 0xFFFFFFFF), descending=False)
    source_lane = (key & (BLOCK - 1)).to(tl.int32)
    sorted_digit = tl.minimum(key // BLOCK, BINS - 1).to(tl.int32)
    source = tl.gather(assignment, source_lane, 0)
    bins = tl.arange(0, BINS).to(tl.int64)
    total = tl.load(prefix + bins * chunks + chunks - 1)
    preceding = tl.load(prefix + bins * chunks + chunk - 1, chunk > 0, 0)
    local_count = tl.load(prefix + bins * chunks + chunk) - preceding
    local_begin = tl.cumsum(local_count, 0) - local_count
    global_begin = tl.cumsum(total, 0) - total
    destination = tl.gather(global_begin + preceding - local_begin, sorted_digit, 0) + lane.to(tl.int64)
    selected = lane.to(tl.int64) < tl.minimum(BLOCK, assignments - chunk * BLOCK)
    if WRITE_ORDER:
        tl.store(output_order + destination, source, selected)
    if FINAL:
        tl.store(inverse + source, destination, selected)
    if WRITE_KEYS:
        sorted_expert = tl.gather(expert, source_lane, 0)
        first = (sorted_expert >> SHIFT) << SHIFT
        # An interval with no interior expert has no sorted-key readers.
        searchable = first + 1 < key_experts
        tl.store(sorted_keys + destination, sorted_expert, selected & searchable)


@triton.jit(do_not_specialize=["assignments", "experts", "chunks"])
def _routing_offsets(
    sorted_keys,
    prefix,
    offsets,
    assignments,
    experts,
    chunks,
    BLOCK: tl.constexpr,
    BINS: tl.constexpr,
    SHIFT: tl.constexpr,
):
    bound = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    active = bound < experts
    # The highest radix digit bounds the search to one contiguous key interval.
    bucket = tl.minimum(bound >> SHIFT, BINS - 1).to(tl.int32)
    digits = tl.arange(0, BINS).to(tl.int64)
    counts = tl.load(prefix + (digits + 1) * chunks.to(tl.int64) - 1)
    ends = tl.cumsum(counts, 0)
    low = tl.gather(ends - counts, bucket, 0).to(tl.int64)
    inside = active & ((bound & ((1 << SHIFT) - 1)) != 0)
    high = tl.where(inside, tl.gather(ends, bucket, 0).to(tl.int64), low)
    while tl.sum((low < high).to(tl.int32), 0) > 0:
        live = low < high
        middle = low + (high - low) // 2
        expert = tl.load(sorted_keys + middle, live, 0)
        right = expert < bound
        low = tl.where(live & right, middle + 1, low)
        high = tl.where(live & ~right, middle, high)
    tl.store(offsets + bound, low, active)
    if tl.program_id(0) == 0:
        tl.store(offsets + experts, assignments)
