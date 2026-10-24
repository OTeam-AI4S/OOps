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

import torch
import triton
import triton.language as tl
from torch import Tensor

from oops.core._math import _ceil_div, _next_power_of_two
from oops.runtime import CUDA_MAX_GRID_X, INT32_MAX, unsupported

from . import routing_kernel


def _routing_metadata(
    expert_indices: Tensor,
    num_experts: int,
    *,
    return_order: bool = False,
    compact_indices: bool = False,
) -> tuple[Tensor | None, Tensor, Tensor]:
    """Build stable expert offsets and inverse, retaining sorted order when needed."""
    expert_indices = expert_indices.resolve_neg()
    tokens, top_k = expert_indices.shape
    assignments = tokens * top_k
    # The native API exposes int64 maps. Bounded FP8 windows can use compact internal maps.
    assert not compact_indices or assignments <= INT32_MAX
    index_dtype = torch.int32 if compact_indices else torch.int64
    prefix_dtype = torch.int32 if assignments <= INT32_MAX else torch.int64
    inverse = torch.empty((tokens, top_k), device=expert_indices.device, dtype=index_dtype)
    row_offsets = torch.empty((num_experts + 1,), device=expert_indices.device, dtype=index_dtype)
    if not assignments:
        order = inverse.reshape(-1) if return_order else None
        return order, row_offsets.zero_(), inverse
    block = 512
    chunks = _ceil_div(assignments, block)
    offset_block = min(256, _next_power_of_two(num_experts))
    offset_programs = _ceil_div(num_experts, offset_block)
    if max(chunks, offset_programs) > CUDA_MAX_GRID_X:
        raise unsupported("moe_dispatch", "exceeds CUDA launch limits")
    expert_bits = max(1, (num_experts - 1).bit_length())
    bits = min(8, expert_bits)
    order = None
    sorted_keys = None
    for shift in range(0, expert_bits, bits):
        final = shift + bits >= expert_bits
        bins = 1 << min(bits, expert_bits - shift)
        write_order = return_order or not final
        counts = torch.empty((bins, chunks), device=expert_indices.device, dtype=torch.int32)
        arguments = (assignments, chunks, top_k, *expert_indices.stride(), shift, bins, block)
        routing_kernel._count_digits[(chunks,)](
            expert_indices,
            order if order is not None else inverse,
            counts,
            *arguments,
            order is None,
            num_warps=4,
        )
        prefix = counts if chunks == 1 else counts.cumsum(1, dtype=prefix_dtype)
        del counts
        destination = (
            torch.empty((assignments,), device=expert_indices.device, dtype=index_dtype) if write_order else inverse
        )
        if final and shift:
            sorted_keys = expert_indices.new_empty((assignments,))
        routing_kernel._scatter_digits[(chunks,)](
            expert_indices,
            order if order is not None else inverse,
            prefix,
            destination,
            inverse,
            *arguments,
            order is None,
            final,
            WRITE_ORDER=write_order,
            sorted_keys=sorted_keys,
            key_experts=num_experts,
            row_offsets=row_offsets if final and shift == 0 else None,
            num_warps=4,
        )
        order = destination
    if sorted_keys is not None:
        routing_kernel._routing_offsets[(offset_programs,)](
            sorted_keys,
            prefix,
            row_offsets,
            assignments,
            num_experts,
            chunks,
            offset_block,
            bins,
            shift,
            num_warps=4,
        )
    return order if return_order else None, row_offsets, inverse


@triton.jit
def _sorted_route_keys(
    inverse_ptr,
    token,
    active,
    slot_start,
    top_k: tl.constexpr,
    token_stride: tl.constexpr,
    slot_stride: tl.constexpr,
    block_routes: tl.constexpr,
    narrow: tl.constexpr,
):
    lanes = tl.arange(0, block_routes)
    slots = slot_start + lanes.to(tl.int64)
    live = active[:, None] & (slots[None, :] < top_k)
    rows = tl.load(inverse_ptr + token[:, None] * token_stride + slots[None, :] * slot_stride, live, 0)
    key_type: tl.constexpr = tl.int32 if narrow else tl.int64
    sentinel: tl.constexpr = 0x7FFFFFFF if narrow else 0x7FFFFFFFFFFFFFFF
    # Keep only a tile-local slot in the sort key.
    keys = rows.to(key_type) * block_routes + lanes[None, :]
    return tl.sort(tl.where(live, keys, sentinel), descending=False, dim=1)


@triton.jit(do_not_specialize=["tokens"])
def _sort_route_runs(
    inverse_ptr,
    output_ptr,
    tokens,
    top_k: tl.constexpr,
    token_stride: tl.constexpr,
    slot_stride: tl.constexpr,
    block_routes: tl.constexpr,
    narrow: tl.constexpr,
):
    runs: tl.constexpr = tl.cdiv(top_k, block_routes)
    for program in range(tl.program_id(0).to(tl.int64), tl.cast(tokens, tl.int64) * runs, tl.num_programs(0)):
        row = program // runs
        token = row + tl.arange(0, 1)
        start = (program % runs) * block_routes
        ordered = _sorted_route_keys(
            inverse_ptr, token, token < tokens, start, top_k, token_stride, slot_stride, block_routes, narrow
        )
        ranks = start + tl.arange(0, block_routes)
        slots = start + ordered.reshape((block_routes,)) % block_routes
        tl.store(output_ptr + row * top_k + ranks, slots, ranks < top_k)


@triton.jit(do_not_specialize=["assignments", "run_width"])
def _merge_route_runs(
    inverse_ptr,
    order_ptr,
    output_ptr,
    assignments,
    run_width,
    top_k: tl.constexpr,
    token_stride: tl.constexpr,
    slot_stride: tl.constexpr,
    block: tl.constexpr,
):
    blocks = tl.cdiv(tl.cast(assignments, tl.int64), block)
    for program in range(tl.program_id(0).to(tl.int64), blocks, tl.num_programs(0)):
        index = program * block + tl.arange(0, block)
        live = index < assignments
        token, rank = index // top_k, index % top_k
        row_start = token * top_k
        slot = tl.load(order_ptr + index, live, 0).to(tl.int64)
        key = tl.load(inverse_ptr + token * token_stride + slot * slot_stride, live, 0)
        run = rank // run_width
        partner = (run ^ 1) * run_width
        upper = tl.minimum(tl.maximum(top_k - partner, 0), run_width)
        lower = tl.full((block,), 0, tl.int64)
        # A packed row is unique, so its position in the partner is a strict lower bound.
        while tl.max((live & (lower < upper)).to(tl.int32)) != 0:
            moving = live & (lower < upper)
            middle = lower + (upper - lower) // 2
            other_slot = tl.load(order_ptr + row_start + partner + middle, moving, 0).to(tl.int64)
            other_key = tl.load(inverse_ptr + token * token_stride + other_slot * slot_stride, moving, 0)
            before = other_key < key
            lower = tl.where(moving & before, middle + 1, lower)
            upper = tl.where(moving & ~before, middle, upper)
        merged = (run // 2) * (2 * run_width) + rank % run_width + lower
        tl.store(output_ptr + row_start + merged, slot, live)


def _ordered_route_slots(inverse: Tensor, block_routes: int, *, compact_slots: bool = False) -> Tensor:
    tokens, top_k = inverse.shape
    assignments = tokens * top_k
    slot_dtype = torch.int32 if compact_slots and top_k - 1 <= INT32_MAX else torch.int64
    order = inverse.new_empty((tokens, top_k), dtype=slot_dtype)
    _sort_route_runs[(min(tokens * _ceil_div(top_k, block_routes), CUDA_MAX_GRID_X),)](
        inverse,
        order,
        tokens,
        top_k,
        *inverse.stride(),
        block_routes,
        assignments <= INT32_MAX // block_routes,
        num_warps=4,
    )
    if top_k <= block_routes:
        return order
    scratch = torch.empty_like(order)
    width = block_routes
    while width < top_k:
        _merge_route_runs[(min(_ceil_div(assignments, 128), CUDA_MAX_GRID_X),)](
            inverse, order, scratch, assignments, width, top_k, *inverse.stride(), 128, num_warps=4
        )
        order, scratch = scratch, order
        width *= 2
    return order
