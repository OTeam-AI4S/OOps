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

from oops.core.triton import paged_program_id


@triton.jit(do_not_specialize=["tokens", "program_start"])
def _dispatch_forward(
    input_ptr,
    inverse_ptr,
    output_ptr,
    tokens,
    CHANNELS: tl.constexpr,
    TOP_K: tl.constexpr,
    STRIDE_TOKEN: tl.constexpr,
    STRIDE_CHANNEL: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_CHANNELS: tl.constexpr,
    UNROLL_SLOTS: tl.constexpr = 1,
    HAS_ROUTE_ORDER: tl.constexpr = False,
    route_order_ptr=None,
    program_start=None,
):
    channel_blocks = tl.cdiv(CHANNELS, BLOCK_CHANNELS)
    program = paged_program_id(program_start)
    row = program // channel_blocks * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    channel = program % channel_blocks * BLOCK_CHANNELS + tl.arange(0, BLOCK_CHANNELS)
    active = (row[:, None] < tokens) & (channel[None, :] < CHANNELS)
    value = tl.load(
        input_ptr + row[:, None] * STRIDE_TOKEN + channel[None, :] * STRIDE_CHANNEL, mask=active, other=0
    ).to(output_ptr.dtype.element_ty)
    for slot in (tl.static_range if TOP_K <= UNROLL_SLOTS else range)(TOP_K):
        slot_offset = tl.cast(slot, tl.int64)
        destination = tl.load(inverse_ptr + row * TOP_K + slot_offset, row < tokens, 0)
        tl.store(output_ptr + destination[:, None] * CHANNELS + channel[None, :], value, mask=active)
        if HAS_ROUTE_ORDER:
            if program % channel_blocks == 0:
                tl.store(route_order_ptr + destination, row * TOP_K + slot_offset, mask=row < tokens)


@triton.jit(do_not_specialize=["tokens", "program_start"])
def _dispatch_backward(
    upstream_ptr,
    inverse_ptr,
    output_ptr,
    tokens,
    CHANNELS: tl.constexpr,
    TOP_K: tl.constexpr,
    STRIDE_UPSTREAM_ROW: tl.constexpr,
    STRIDE_UPSTREAM_CHANNEL: tl.constexpr,
    STRIDE_INVERSE_TOKEN: tl.constexpr,
    STRIDE_INVERSE_SLOT: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    BLOCK_CHANNELS: tl.constexpr,
    UNROLL_SLOTS: tl.constexpr = 1,
    program_start=None,
):
    channel_blocks = tl.cdiv(CHANNELS, BLOCK_CHANNELS)
    program = paged_program_id(program_start)
    token = program // channel_blocks * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
    tile = program % channel_blocks
    valid = token < tokens
    channel = tile * BLOCK_CHANNELS + tl.arange(0, BLOCK_CHANNELS)
    active = valid[:, None] & (channel[None, :] < CHANNELS)
    total = tl.zeros((BLOCK_TOKENS, BLOCK_CHANNELS), dtype=tl.float32)
    for slot in (tl.static_range if TOP_K <= UNROLL_SLOTS else range)(TOP_K):
        slot_offset = tl.cast(slot, tl.int64)
        row = tl.load(
            inverse_ptr + token * STRIDE_INVERSE_TOKEN + slot_offset * STRIDE_INVERSE_SLOT,
            mask=valid,
            other=0,
        ).to(tl.int64)
        value = tl.load(
            upstream_ptr + row[:, None] * STRIDE_UPSTREAM_ROW + channel[None, :] * STRIDE_UPSTREAM_CHANNEL,
            mask=active,
            other=0.0,
        ).to(tl.float32)
        total += value
    tl.store(
        output_ptr + token[:, None] * CHANNELS + channel[None, :],
        total.to(output_ptr.dtype.element_ty),
        mask=active,
    )


@triton.jit(do_not_specialize=["scale", "tokens", "program_start"])
def _combine_forward(
    expert_ptr,
    inverse_ptr,
    weights_ptr,
    shared_ptr,
    output_ptr,
    tokens,
    scale,
    CHANNELS: tl.constexpr,
    TOP_K: tl.constexpr,
    STRIDE_EXPERT_ROW: tl.constexpr,
    STRIDE_EXPERT_CHANNEL: tl.constexpr,
    STRIDE_INVERSE_TOKEN: tl.constexpr,
    STRIDE_INVERSE_SLOT: tl.constexpr,
    STRIDE_WEIGHT_TOKEN: tl.constexpr,
    STRIDE_WEIGHT_SLOT: tl.constexpr,
    STRIDE_SHARED_TOKEN: tl.constexpr,
    STRIDE_SHARED_CHANNEL: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    BLOCK_CHANNELS: tl.constexpr,
    UNROLL_SLOTS: tl.constexpr = 1,
    program_start=None,
):
    channel_blocks = tl.cdiv(CHANNELS, BLOCK_CHANNELS)
    program = paged_program_id(program_start)
    token = program // channel_blocks * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
    tile = program % channel_blocks
    valid = token < tokens
    channel = tile * BLOCK_CHANNELS + tl.arange(0, BLOCK_CHANNELS)
    active = valid[:, None] & (channel[None, :] < CHANNELS)
    if HAS_SHARED:
        total = tl.load(
            shared_ptr + token[:, None] * STRIDE_SHARED_TOKEN + channel[None, :] * STRIDE_SHARED_CHANNEL,
            mask=active,
            other=0.0,
        ).to(tl.float32)
    else:
        total = tl.zeros((BLOCK_TOKENS, BLOCK_CHANNELS), dtype=tl.float32)
    for slot in (tl.static_range if TOP_K <= UNROLL_SLOTS else range)(TOP_K):
        slot_offset = tl.cast(slot, tl.int64)
        row = tl.load(
            inverse_ptr + token * STRIDE_INVERSE_TOKEN + slot_offset * STRIDE_INVERSE_SLOT,
            mask=valid,
            other=0,
        ).to(tl.int64)
        value = tl.load(
            expert_ptr + row[:, None] * STRIDE_EXPERT_ROW + channel[None, :] * STRIDE_EXPERT_CHANNEL,
            mask=active,
            other=0.0,
        ).to(tl.float32)
        weight = tl.load(
            weights_ptr + token * STRIDE_WEIGHT_TOKEN + slot_offset * STRIDE_WEIGHT_SLOT,
            mask=valid,
            other=0.0,
        ).to(tl.float32)
        total += (value * weight[:, None]) * scale
    tl.store(
        output_ptr + token[:, None] * CHANNELS + channel[None, :],
        total,
        mask=active,
    )


@triton.jit(do_not_specialize=["scale", "assignments", "program_start"])
def _combine_backward(
    upstream_ptr,
    expert_ptr,
    inverse_ptr,
    weights_ptr,
    grad_expert_ptr,
    grad_weights_ptr,
    assignments,
    scale,
    CHANNELS: tl.constexpr,
    TOP_K: tl.constexpr,
    STRIDE_UPSTREAM_TOKEN: tl.constexpr,
    STRIDE_UPSTREAM_CHANNEL: tl.constexpr,
    STRIDE_EXPERT_ROW: tl.constexpr,
    STRIDE_EXPERT_CHANNEL: tl.constexpr,
    STRIDE_INVERSE_TOKEN: tl.constexpr,
    STRIDE_INVERSE_SLOT: tl.constexpr,
    STRIDE_WEIGHT_TOKEN: tl.constexpr,
    STRIDE_WEIGHT_SLOT: tl.constexpr,
    NEED_EXPERT: tl.constexpr,
    NEED_WEIGHTS: tl.constexpr,
    BLOCK_ASSIGNMENTS: tl.constexpr,
    BLOCK_CHANNELS: tl.constexpr,
    PACKED_ORDER: tl.constexpr = False,
    program_start=None,
):
    assignment = paged_program_id(program_start) * BLOCK_ASSIGNMENTS + tl.arange(0, BLOCK_ASSIGNMENTS)
    valid = assignment < assignments
    if PACKED_ORDER:
        row = assignment
        assignment = tl.load(inverse_ptr + row, mask=valid, other=0).to(tl.int64)
    token, slot = assignment // TOP_K, assignment % TOP_K
    if not PACKED_ORDER:
        row = tl.load(inverse_ptr + token * STRIDE_INVERSE_TOKEN + slot * STRIDE_INVERSE_SLOT, mask=valid, other=0)
    if NEED_EXPERT:
        weight = tl.load(weights_ptr + token * STRIDE_WEIGHT_TOKEN + slot * STRIDE_WEIGHT_SLOT, mask=valid, other=0)
    reduced = tl.zeros((BLOCK_ASSIGNMENTS,), dtype=tl.float32)
    max_channel: tl.constexpr = tl.cdiv(CHANNELS, BLOCK_CHANNELS) * BLOCK_CHANNELS - 1
    channel_type: tl.constexpr = (
        tl.int64 if max_channel * max(1, STRIDE_UPSTREAM_CHANNEL, STRIDE_EXPERT_CHANNEL) >= 1 << 31 else tl.int32
    )
    for tile in range(tl.cdiv(CHANNELS, BLOCK_CHANNELS)):
        channel = tl.cast(tile, channel_type) * BLOCK_CHANNELS + tl.arange(0, BLOCK_CHANNELS)
        upstream = tl.load(
            upstream_ptr + token[:, None] * STRIDE_UPSTREAM_TOKEN + channel[None, :] * STRIDE_UPSTREAM_CHANNEL,
            mask=valid[:, None] & (channel[None, :] < CHANNELS),
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.float32)
        scaled = upstream * scale
        if NEED_EXPERT:
            tl.store(
                grad_expert_ptr + row[:, None] * CHANNELS + channel[None, :],
                scaled * weight[:, None],
                mask=valid[:, None] & (channel[None, :] < CHANNELS),
            )
        if NEED_WEIGHTS:
            value = tl.load(
                expert_ptr + row[:, None] * STRIDE_EXPERT_ROW + channel[None, :] * STRIDE_EXPERT_CHANNEL,
                mask=valid[:, None] & (channel[None, :] < CHANNELS),
                other=0.0,
            ).to(tl.float32)
            products = tl.where(channel[None, :] < CHANNELS, scaled * value, 0.0)
            reduced += tl.sum(products, axis=1)
    if NEED_WEIGHTS:
        tl.store(grad_weights_ptr + assignment, reduced, mask=valid)
