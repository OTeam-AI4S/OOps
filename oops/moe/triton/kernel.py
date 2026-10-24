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

from oops.core.triton import add_rn, negate_float_bits, paged_program_id

from .route_order import _sorted_route_keys


@triton.jit
def _multiply(left, right):
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", constraints="=f,f,f", args=[left, right], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _inverse_rows(
    inverse_ptr,
    token,
    valid,
    stride_token,
    stride_slot,
    top_k: tl.constexpr,
    block_k: tl.constexpr,
    narrow: tl.constexpr = False,
):
    slots = tl.arange(0, block_k)
    active = valid[:, None] & (slots[None, :] < top_k)
    compact: tl.constexpr = narrow or inverse_ptr.dtype.element_ty == tl.int32
    index_type: tl.constexpr = tl.int32 if compact else tl.int64
    sentinel: tl.constexpr = 0x7FFFFFFF if compact else 0x7FFFFFFFFFFFFFFF
    rows = tl.load(
        inverse_ptr + token[:, None] * stride_token + slots[None, :].to(tl.int64) * stride_slot,
        mask=active,
        other=0,
    ).to(index_type)
    rows = tl.where(active, rows, sentinel)
    return rows, tl.sort(rows, descending=False, dim=1)


@triton.jit(do_not_specialize=["tokens", "scale", "program_start"])
def _dispatch_forward(
    input_ptr,
    inverse_ptr,
    output_ptr,
    tokens,
    channels: tl.constexpr,
    top_k: tl.constexpr,
    stride_token: tl.constexpr,
    stride_channel: tl.constexpr,
    block_rows: tl.constexpr,
    block_channels: tl.constexpr,
    negate_input: tl.constexpr = False,
    weights_ptr=None,
    scale=1.0,
    stride_inverse_token: tl.constexpr = 0,
    stride_inverse_slot: tl.constexpr = 0,
    stride_weight_token: tl.constexpr = 0,
    stride_weight_slot: tl.constexpr = 0,
    weighted: tl.constexpr = False,
    unroll_slots: tl.constexpr = 1,
    program_start=None,
):
    channel_blocks = tl.cdiv(channels, block_channels)
    program = paged_program_id(program_start)
    row = program // channel_blocks * block_rows + tl.arange(0, block_rows)
    channel = program % channel_blocks * block_channels + tl.arange(0, block_channels)
    active = (row[:, None] < tokens) & (channel[None, :] < channels)
    value = tl.load(input_ptr + row[:, None] * stride_token + channel[None, :] * stride_channel, mask=active, other=0)
    value = negate_float_bits(value) if negate_input else value
    if weighted:
        value = _multiply(value.to(tl.float32), scale)
    else:
        value = value.to(output_ptr.dtype.element_ty)
    inverse_token_stride = stride_inverse_token if weighted else top_k
    inverse_slot_stride = stride_inverse_slot if weighted else 1
    for slot in (tl.static_range if top_k <= unroll_slots else range)(top_k):
        slot_offset = tl.cast(slot, tl.int64)
        destination = tl.load(
            inverse_ptr + row * inverse_token_stride + slot_offset * inverse_slot_stride, row < tokens, 0
        )
        routed = value
        if weighted:
            weight = tl.load(
                weights_ptr + row * stride_weight_token + slot_offset * stride_weight_slot, row < tokens, 0
            )
            routed = _multiply(value, weight[:, None])
        tl.store(output_ptr + destination[:, None] * channels + channel[None, :], routed, mask=active)


@triton.jit(do_not_specialize=["tokens", "program_start"])
def _dispatch_backward(
    grad_ptr,
    inverse_ptr,
    output_ptr,
    tokens,
    channels: tl.constexpr,
    top_k: tl.constexpr,
    stride_grad_row: tl.constexpr,
    stride_grad_channel: tl.constexpr,
    stride_inverse_token: tl.constexpr,
    stride_inverse_slot: tl.constexpr,
    block_tokens: tl.constexpr,
    block_channels: tl.constexpr,
    block_k: tl.constexpr,
    narrow_rows: tl.constexpr = False,
    negate_gradient: tl.constexpr = False,
    ordered_slots=None,
    program_start=None,
):
    channel_blocks = tl.cdiv(channels, block_channels)
    program = paged_program_id(program_start)
    token = program // channel_blocks * block_tokens + tl.arange(0, block_tokens)
    tile = program % channel_blocks
    valid = token < tokens
    channel = tile * block_channels + tl.arange(0, block_channels)
    if ordered_slots is None:
        _, ordered = _inverse_rows(
            inverse_ptr, token, valid, stride_inverse_token, stride_inverse_slot, top_k, block_k, narrow_rows
        )
        slots = tl.arange(0, block_k)
    total = tl.full((block_tokens, block_channels), 0, tl.float32)
    for rank in (tl.static_range if ordered_slots is None else range)(top_k):
        if ordered_slots is None:
            row = tl.sum(tl.where(slots[None, :] == rank, ordered, 0), axis=1)
            row = tl.where(valid, row, 0)
        else:
            slot = tl.load(ordered_slots + token * top_k + rank, valid, 0).to(tl.int64)
            row = tl.load(inverse_ptr + token * stride_inverse_token + slot * stride_inverse_slot, valid, 0)
        value = tl.load(
            grad_ptr + row[:, None].to(tl.int64) * stride_grad_row + channel[None, :] * stride_grad_channel,
            mask=valid[:, None] & (channel[None, :] < channels),
            other=0,
        )
        value = (negate_float_bits(value) if negate_gradient else value).to(output_ptr.dtype.element_ty)
        total = add_rn(total, value.to(tl.float32)).to(output_ptr.dtype.element_ty).to(tl.float32)
    tl.store(
        output_ptr + token[:, None] * channels + channel[None, :],
        total,
        mask=valid[:, None] & (channel[None, :] < channels),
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
    channels: tl.constexpr,
    top_k: tl.constexpr,
    stride_expert_row: tl.constexpr,
    stride_expert_channel: tl.constexpr,
    stride_inverse_token: tl.constexpr,
    stride_inverse_slot: tl.constexpr,
    stride_weight_token: tl.constexpr,
    stride_weight_slot: tl.constexpr,
    stride_shared_token: tl.constexpr,
    stride_shared_channel: tl.constexpr,
    has_shared: tl.constexpr,
    block_tokens: tl.constexpr,
    block_channels: tl.constexpr,
    block_k: tl.constexpr,
    narrow_order: tl.constexpr = False,
    negate_expert: tl.constexpr = False,
    negate_shared: tl.constexpr = False,
    ordered_slots=None,
    program_start=None,
):
    channel_blocks = tl.cdiv(channels, block_channels)
    program = paged_program_id(program_start)
    token = program // channel_blocks * block_tokens + tl.arange(0, block_tokens)
    tile = program % channel_blocks
    valid = token < tokens
    channel = tile * block_channels + tl.arange(0, block_channels)
    if ordered_slots is None:
        ordered = _sorted_route_keys(
            inverse_ptr, token, valid, 0, top_k, stride_inverse_token, stride_inverse_slot, block_k, narrow_order
        )
    if has_shared:
        total = tl.load(
            shared_ptr + token[:, None] * stride_shared_token + channel[None, :] * stride_shared_channel,
            mask=valid[:, None] & (channel[None, :] < channels),
            other=0,
        )
        if negate_shared:
            total = negate_float_bits(total)
    else:
        total = tl.full((block_tokens, block_channels), 0, tl.float32)
    for rank in (tl.static_range if ordered_slots is None else range)(top_k):
        if ordered_slots is None:
            rank_column = tl.full((block_tokens, 1), rank, tl.int32)
            key = tl.gather(ordered, rank_column, 1).reshape((block_tokens,))
            row, slot = key // block_k, key % block_k
        else:
            slot = tl.load(ordered_slots + token * top_k + rank, valid, 0).to(tl.int64)
            row = tl.load(inverse_ptr + token * stride_inverse_token + slot * stride_inverse_slot, valid, 0)
        value = tl.load(
            expert_ptr + row[:, None].to(tl.int64) * stride_expert_row + channel[None, :] * stride_expert_channel,
            mask=valid[:, None] & (channel[None, :] < channels),
            other=0,
        ).to(tl.float32)
        if negate_expert:
            value = negate_float_bits(value)
        weight = tl.load(
            weights_ptr + token * stride_weight_token + slot.to(tl.int64) * stride_weight_slot,
            mask=valid,
            other=0,
        )
        total = add_rn(total, _multiply(_multiply(value, weight[:, None]), scale))
    tl.store(
        output_ptr + token[:, None] * channels + channel[None, :],
        total,
        mask=valid[:, None] & (channel[None, :] < channels),
    )


@triton.jit(do_not_specialize=["scale", "assignments", "program_start"])
def _combine_backward(
    grad_ptr,
    expert_ptr,
    inverse_ptr,
    weights_ptr,
    grad_expert_ptr,
    grad_weights_ptr,
    assignments,
    scale,
    channels: tl.constexpr,
    top_k: tl.constexpr,
    stride_grad_token: tl.constexpr,
    stride_grad_channel: tl.constexpr,
    stride_expert_row: tl.constexpr,
    stride_expert_channel: tl.constexpr,
    stride_inverse_token: tl.constexpr,
    stride_inverse_slot: tl.constexpr,
    stride_weight_token: tl.constexpr,
    stride_weight_slot: tl.constexpr,
    need_expert: tl.constexpr,
    need_weights: tl.constexpr,
    block_assignments: tl.constexpr,
    block_channels: tl.constexpr,
    negate_expert: tl.constexpr = False,
    negate_gradient: tl.constexpr = False,
    program_start=None,
):
    assignment = paged_program_id(program_start) * block_assignments + tl.arange(0, block_assignments)
    valid = assignment < assignments
    token, slot = assignment // top_k, assignment % top_k
    row = tl.load(inverse_ptr + token * stride_inverse_token + slot * stride_inverse_slot, mask=valid, other=0)
    if need_expert:
        weight = tl.load(weights_ptr + token * stride_weight_token + slot * stride_weight_slot, mask=valid, other=0)
    reduced = tl.full((block_assignments,), 0, tl.float32)
    max_channel: tl.constexpr = tl.cdiv(channels, block_channels) * block_channels - 1
    channel_type: tl.constexpr = (
        tl.int64 if max_channel * max(1, stride_grad_channel, stride_expert_channel) >= 1 << 31 else tl.int32
    )
    for tile in range(tl.cdiv(channels, block_channels)):
        channel = tl.cast(tile, channel_type) * block_channels + tl.arange(0, block_channels)
        upstream = tl.load(
            grad_ptr + token[:, None] * stride_grad_token + channel[None, :] * stride_grad_channel,
            mask=valid[:, None] & (channel[None, :] < channels),
            other=0,
        ).to(tl.float32)
        scaled = _multiply(negate_float_bits(upstream) if negate_gradient else upstream, scale)
        if need_expert:
            tl.store(
                grad_expert_ptr + row[:, None] * channels + channel[None, :],
                _multiply(scaled, weight[:, None]),
                mask=valid[:, None] & (channel[None, :] < channels),
            )
        if need_weights:
            value = tl.load(
                expert_ptr + row[:, None] * stride_expert_row + channel[None, :] * stride_expert_channel,
                mask=valid[:, None] & (channel[None, :] < channels),
                other=0,
            ).to(tl.float32)
            if negate_expert:
                value = negate_float_bits(value)
            products = tl.where(channel[None, :] < channels, _multiply(scaled, value), 0.0)
            reduced = add_rn(reduced, tl.sum(products, axis=1))
    if need_weights:
        tl.store(grad_weights_ptr + assignment, reduced, mask=valid)
