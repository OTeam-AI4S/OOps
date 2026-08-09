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
from triton.language.extra.cuda import libdevice

from oops.core.triton import paged_program_id, round_tf32, tile_loop_bound


@triton.jit
def _msa_sequence_major_order(token_offsets_ptr, order_ptr, tokens, depth, samples: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block).to(tl.int64)
    live = row < tl.cast(tokens, tl.int64) * depth
    low = tl.full((block,), 0, tl.int32)
    high = tl.full((block,), samples, tl.int32)
    for _ in range(samples.bit_length()):
        middle = (low + high) // 2
        begin = tl.load(token_offsets_ptr + middle, middle < samples, 0x7FFFFFFFFFFFFFFF).to(tl.int64) * depth
        before = (middle < samples) & (begin <= row)
        low = tl.where(before, middle, low)
        high = tl.where(before, high, middle)
    begin = tl.load(token_offsets_ptr + low).to(tl.int64)
    end = tl.load(token_offsets_ptr + low + 1).to(tl.int64)
    size = tl.maximum(end - begin, 1)
    local = row - begin * depth
    source = (local // size) * tokens + begin + local % size
    tl.store(order_ptr + row, source, live)


@triton.jit
def _count_vjp(upstream, numerator, denominator, divide_before: tl.constexpr):
    scaled = tl.div_rn(numerator, denominator)
    if not divide_before:
        scaled = tl.div_rn(scaled, denominator)
    return -upstream * scaled


@triton.jit
def _outer_product_count_backward(
    upstream_ptr,
    numerator_ptr,
    count_ptr,
    bias_ptr,
    out_ptr,
    rows,
    query_count,
    key_count,
    upstream_batch_stride,
    upstream_query_stride,
    upstream_key_stride,
    upstream_channel_stride,
    channels: tl.constexpr,
    eps: tl.constexpr,
    divide_before: tl.constexpr,
    clamp: tl.constexpr,
    has_bias: tl.constexpr,
    has_numerator: tl.constexpr,
    block_rows: tl.constexpr,
    block_channels: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * block_rows + tl.arange(0, block_rows).to(tl.int64)
    query_row = row // key_count
    batch = query_row // query_count
    query = query_row % query_count
    key = row % key_count
    upstream_offset = batch * upstream_batch_stride + query * upstream_query_stride + key * upstream_key_stride
    count = tl.load(count_ptr + row, mask=row < rows, other=0.0).to(tl.float32)
    raw_count = count if divide_before else count + eps
    denominator = tl.maximum(raw_count, 1.0) if divide_before or clamp else raw_count
    total = tl.zeros((block_rows,), tl.float32)
    for start in range(0, tile_loop_bound(channels, block_channels), block_channels):
        channel = start + tl.arange(0, block_channels)
        valid = (row[:, None] < rows) & (channel[None, :] < channels)
        upstream = tl.load(
            upstream_ptr + upstream_offset[:, None] + channel[None, :].to(tl.int64) * upstream_channel_stride,
            mask=valid,
            other=0.0,
        ).to(tl.float32)
        numerator = tl.zeros((block_rows, block_channels), tl.float32)
        if has_numerator:
            numerator = tl.load(
                numerator_ptr + row[:, None] * channels + channel[None, :],
                mask=valid,
                other=0.0,
            ).to(tl.float32)
        if has_bias and not divide_before:
            bias = tl.load(bias_ptr + channel, mask=channel < channels, other=0.0).to(tl.float32)
            numerator += bias[None, :]
        product = _count_vjp(upstream, numerator, denominator[:, None], divide_before)
        total += tl.sum(tl.where(valid, product, 0.0), axis=1)
    if divide_before or clamp:
        total = tl.where(raw_count >= 1.0, total, 0.0)
    tl.store(out_ptr + row, total, mask=row < rows)


@triton.jit
def _msa_dual_projection_forward(
    msa_ptr,
    norm_w_ptr,
    norm_b_ptr,
    left_w_ptr,
    right_w_ptr,
    left_b_ptr,
    right_b_ptr,
    left_out_ptr,
    right_out_ptr,
    rows,
    K,
    H,
    msa_depth,
    tokens,
    stride_batch,
    stride_depth,
    stride_token,
    stride_channel: tl.constexpr,
    eps: tl.constexpr,
    block_rows: tl.constexpr,
    block_k: tl.constexpr,
    block_h: tl.constexpr,
    has_left_bias: tl.constexpr,
    has_right_bias: tl.constexpr,
    input_precision: tl.constexpr,
    contiguous_rows: tl.constexpr,
    single_input_tile: tl.constexpr,
    flat_grid: tl.constexpr = False,
) -> None:
    if flat_grid:
        tile = tl.program_id(0).to(tl.int64)
        hidden_tiles = tl.cdiv(H, block_h)
        row_tile, hidden_tile = tile // hidden_tiles, tile % hidden_tiles
    else:
        row_tile, hidden_tile = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    row = row_tile * block_rows + tl.arange(0, block_rows).to(tl.int64)
    hidden = hidden_tile * block_h + tl.arange(0, block_h).to(tl.int64)
    row_mask = row < rows
    hidden_mask = hidden < H
    if contiguous_rows:
        row_offset = row * K
    else:
        sequence_row = row // tokens
        row_offset = (
            sequence_row // msa_depth * stride_batch
            + sequence_row % msa_depth * stride_depth
            + row % tokens * stride_token
        )
    row_base = msa_ptr + row_offset[:, None]

    denom_k = tl.maximum(K, 1)
    origin = tl.load(msa_ptr + row_offset, mask=row_mask & (K > 0), other=0.0).to(tl.float32)
    if single_input_tile:
        k = tl.arange(0, block_k)
        k_mask = k < K
        x = tl.load(
            row_base + k[None, :].to(tl.int64) * stride_channel,
            mask=row_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        shifted = tl.where(k_mask[None, :], x.to(tl.float32) - origin[:, None], 0.0)
        mean = tl.sum(shifted, axis=1) / denom_k
        centered = tl.where(k_mask[None, :], shifted - mean[:, None], 0.0)
        variance = tl.sum(centered * centered, axis=1) / denom_k
        rstd = tl.rsqrt(variance + eps)
        norm_w = tl.load(norm_w_ptr + k, mask=k_mask, other=0.0).to(tl.float32)
        norm_b = tl.load(norm_b_ptr + k, mask=k_mask, other=0.0).to(tl.float32)
        left_w = tl.load(
            left_w_ptr + hidden[:, None] * K + k[None, :],
            mask=hidden_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        right_w = tl.load(
            right_w_ptr + hidden[:, None] * K + k[None, :],
            mask=hidden_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        x_norm = tl.where(
            k_mask[None, :],
            (centered * rstd[:, None] * norm_w[None, :] + norm_b[None, :]).to(left_w.dtype),
            tl.full((), 0.0, left_w.dtype),
        )
        if input_precision == "tf32":
            x_norm = round_tf32(x_norm)
            left_w = round_tf32(left_w)
            right_w = round_tf32(right_w)
        left = tl.dot(x_norm, tl.trans(left_w), input_precision=input_precision)
        right = tl.dot(x_norm, tl.trans(right_w), input_precision=input_precision)
    else:
        total = tl.zeros((block_rows,), dtype=tl.float32)
        input_tiles = (K - 1) // block_k + 1
        for tile in range(input_tiles):
            k = tile * block_k + tl.arange(0, block_k)
            k_mask = k < K
            x_float = tl.load(
                row_base + k[None, :].to(tl.int64) * stride_channel,
                mask=row_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            shifted = tl.where(k_mask[None, :], x_float - origin[:, None], 0.0)
            total += tl.sum(shifted, axis=1)
        mean = total / denom_k
        sum_squares = tl.zeros((block_rows,), dtype=tl.float32)
        for tile in range(input_tiles):
            k = tile * block_k + tl.arange(0, block_k)
            k_mask = k < K
            x_float = tl.load(
                row_base + k[None, :].to(tl.int64) * stride_channel,
                mask=row_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            centered = tl.where(k_mask[None, :], (x_float - origin[:, None]) - mean[:, None], 0.0)
            sum_squares += tl.sum(centered * centered, axis=1)
        variance = sum_squares / denom_k
        rstd = tl.rsqrt(variance + eps)

        left = tl.zeros((block_rows, block_h), dtype=tl.float32)
        right = tl.zeros((block_rows, block_h), dtype=tl.float32)
        for tile in range(input_tiles):
            k = tile * block_k + tl.arange(0, block_k)
            k_mask = k < K
            x = tl.load(
                row_base + k[None, :].to(tl.int64) * stride_channel,
                mask=row_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            centered = tl.where(k_mask[None, :], (x.to(tl.float32) - origin[:, None]) - mean[:, None], 0.0)
            norm_w = tl.load(norm_w_ptr + k, mask=k_mask, other=0.0).to(tl.float32)
            norm_b = tl.load(norm_b_ptr + k, mask=k_mask, other=0.0).to(tl.float32)
            left_w = tl.load(
                left_w_ptr + hidden[:, None] * K + k[None, :],
                mask=hidden_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            right_w = tl.load(
                right_w_ptr + hidden[:, None] * K + k[None, :],
                mask=hidden_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            x_norm = tl.where(
                k_mask[None, :],
                (centered * rstd[:, None] * norm_w[None, :] + norm_b[None, :]).to(left_w.dtype),
                tl.full((), 0.0, left_w.dtype),
            )
            if input_precision == "tf32":
                x_norm = round_tf32(x_norm)
                left_w = round_tf32(left_w)
                right_w = round_tf32(right_w)
            left += tl.dot(x_norm, tl.trans(left_w), input_precision=input_precision)
            right += tl.dot(x_norm, tl.trans(right_w), input_precision=input_precision)

    if has_left_bias:
        left_bias = tl.load(left_b_ptr + hidden, mask=hidden_mask, other=0.0).to(tl.float32)
        left += left_bias[None, :]
    if has_right_bias:
        right_bias = tl.load(right_b_ptr + hidden, mask=hidden_mask, other=0.0).to(tl.float32)
        right += right_bias[None, :]

    out_offsets = row[:, None].to(tl.int64) * H + hidden[None, :]
    tl.store(left_out_ptr + out_offsets, left, mask=row_mask[:, None] & hidden_mask[None, :])
    tl.store(right_out_ptr + out_offsets, right, mask=row_mask[:, None] & hidden_mask[None, :])


@triton.jit
def _project_outer_mean_forward(
    outer_ptr,
    count_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    total_chunk_pairs,
    chunk_start,
    key_start,
    chunk_tokens,
    tokens,
    output_tokens,
    hidden: tl.constexpr,
    hidden_side: tl.constexpr,
    channels: tl.constexpr,
    denominator_eps: tl.constexpr,
    divide_before_projection: tl.constexpr,
    clamp_denominator: tl.constexpr,
    bias_kind: tl.constexpr,
    block_pairs: tl.constexpr,
    block_channels: tl.constexpr,
    block_hidden: tl.constexpr,
    row_aligned: tl.constexpr,
    input_precision: tl.constexpr,
    flat_grid: tl.constexpr = False,
    projection_only: tl.constexpr = False,
    outer_batch_stride: tl.constexpr = 0,
    outer_row_stride: tl.constexpr = 0,
    count_stride: tl.constexpr = 1,
) -> None:
    lane = tl.arange(0, block_pairs).to(tl.int64)
    if row_aligned:
        row_j = tl.program_id(0).to(tl.int64) * block_pairs + lane
        pair_row = tl.program_id(1).to(tl.int64)
        pair_offsets = pair_row * tokens + row_j
        channel_program = tl.program_id(2)
        pair_mask = row_j < tokens
        batch = pair_row // chunk_tokens
        local_i = pair_row - batch * chunk_tokens
        native_pair_base = pair_row * tokens * hidden + row_j * hidden_side
    else:
        if flat_grid:
            channel_tiles: tl.constexpr = tl.cdiv(channels, block_channels)
            tile = tl.program_id(1).to(tl.int64) * tl.num_programs(0) + tl.program_id(0)
            pair_block = tile // channel_tiles
            channel_program = tile % channel_tiles
        else:
            pair_block = tl.program_id(0).to(tl.int64)
            channel_program = tl.program_id(1)
        pair_offsets = pair_block * block_pairs + lane
        pair_mask = pair_offsets < total_chunk_pairs
        batch = pair_offsets // chunk_tokens // tokens
        pair_in_batch = pair_offsets - batch * chunk_tokens * tokens
        local_i = pair_in_batch // tokens
        row_j = pair_in_batch - local_i * tokens
        native_pair_base = (batch * chunk_tokens + local_i).to(tl.int64) * tokens * hidden + row_j.to(
            tl.int64
        ) * hidden_side
    if projection_only:
        native_pair_base = batch * outer_batch_stride + local_i * outer_row_stride + row_j * hidden_side
    channel_offsets = channel_program.to(tl.int64) * block_channels + tl.arange(0, block_channels).to(tl.int64)
    channel_mask = channel_offsets < channels

    row_i = local_i + chunk_start
    global_pair = (
        batch.to(tl.int64) * output_tokens * output_tokens + row_i.to(tl.int64) * output_tokens + key_start + row_j
    )

    if divide_before_projection or not projection_only:
        count_pair = pair_offsets if projection_only else global_pair
        count = tl.load(count_ptr + count_pair * count_stride, mask=pair_mask, other=0.0).to(tl.float32)
    if divide_before_projection:
        inverse_count = 1.0 / tl.maximum(count, 1.0)
    proj_dtype: tl.constexpr = weight_ptr.dtype.element_ty
    acc = tl.zeros((block_pairs, block_channels), tl.float32)
    for hidden_start in range(0, tile_loop_bound(hidden, block_hidden), block_hidden):
        hidden_offsets = hidden_start + tl.arange(0, block_hidden)
        hidden_mask = hidden_offsets < hidden
        hidden_left = hidden_offsets // hidden_side
        hidden_right = hidden_offsets - hidden_left * hidden_side
        outer_offsets = (
            native_pair_base[:, None] + hidden_left[None, :].to(tl.int64) * tokens * hidden_side + hidden_right[None, :]
        )
        weight_offsets = channel_offsets[None, :].to(tl.int64) * hidden + hidden_offsets[:, None]
        outer = tl.load(outer_ptr + outer_offsets, mask=pair_mask[:, None] & hidden_mask[None, :], other=0.0)
        weight = tl.load(weight_ptr + weight_offsets, mask=hidden_mask[:, None] & channel_mask[None, :], other=0.0)
        if divide_before_projection:
            outer = (outer.to(tl.float32) * inverse_count[:, None]).to(proj_dtype)
        else:
            outer = outer.to(proj_dtype)
        if input_precision == "tf32":
            outer = round_tf32(outer)
            weight = round_tf32(weight)
        acc += tl.dot(outer, weight, out_dtype=tl.float32, input_precision=input_precision)

    # Round the projection before its epilogue, as at the public activation boundary.
    acc = acc.to(out_ptr.dtype.element_ty).to(tl.float32)
    if projection_only:
        output_pairs = pair_offsets
    else:
        if bias_kind == 1:
            bias = tl.load(bias_ptr + channel_offsets, mask=channel_mask, other=0.0).to(tl.float32)
            acc += bias[None, :]
        if not divide_before_projection:
            denominator = count + denominator_eps
            if clamp_denominator:
                denominator = tl.maximum(denominator, 1.0)
            acc = acc / denominator[:, None]
        output_pairs = global_pair

    out_offsets = output_pairs[:, None].to(tl.int64) * channels + channel_offsets[None, :]
    tl.store(out_ptr + out_offsets, acc, mask=pair_mask[:, None] & channel_mask[None, :])


@triton.jit
def _empty_outer_epilogue(
    count_ptr,
    bias_ptr,
    out_ptr,
    total_pairs,
    channels: tl.constexpr,
    denominator_eps: tl.constexpr,
    divide_before_projection: tl.constexpr,
    clamp_denominator: tl.constexpr,
    has_bias: tl.constexpr,
    count_stride: tl.constexpr,
    block: tl.constexpr,
    program_start=None,
) -> None:
    entry = paged_program_id(program_start) * block + tl.arange(0, block).to(tl.int64)
    total_elements = tl.cast(total_pairs, tl.int64) * channels
    active = entry < total_elements
    channel = entry % channels
    pair = entry // channels
    value = tl.zeros((block,), tl.float32)
    if has_bias:
        value += tl.load(bias_ptr + channel, mask=active, other=0.0).to(tl.float32)
    if not divide_before_projection:
        count = tl.load(count_ptr + pair * count_stride, mask=active, other=0.0).to(tl.float32)
        denominator = count + denominator_eps
        if clamp_denominator:
            denominator = tl.maximum(denominator, 1.0)
        value = value / denominator
    tl.store(out_ptr + entry, value, mask=active)


@triton.jit
def _project_outer_mean_backward_weight(
    upstream_ptr,
    outer_ptr,
    count_ptr,
    partial_ptr,
    pairs,
    tokens,
    chunk_tokens,
    outer_batch_stride,
    outer_row_stride,
    hidden_side: tl.constexpr,
    channels: tl.constexpr,
    parts: tl.constexpr,
    block_channels: tl.constexpr,
    block_hidden: tl.constexpr,
    block_pairs: tl.constexpr,
    input_precision: tl.constexpr,
    wide_coordinates: tl.constexpr,
    count_stride: tl.constexpr = 1,
    program_start=None,
) -> None:
    hidden: tl.constexpr = hidden_side * hidden_side
    hidden_tiles: tl.constexpr = tl.cdiv(hidden, block_hidden)
    tile = tl.program_id(0)
    if program_start is not None:
        tile = tile.to(tl.int64) + tl.cast(program_start, tl.int64)
    part = tl.program_id(1)
    channel_tile = tile // hidden_tiles
    feature_tile = tile % hidden_tiles
    if channels > 1 << 31:
        channel_tile = channel_tile.to(tl.int64)
    if hidden > 1 << 31:
        feature_tile = feature_tile.to(tl.int64)
    channel = channel_tile * block_channels + tl.arange(0, block_channels)
    feature = feature_tile * block_hidden + tl.arange(0, block_hidden)
    pair_lane = tl.arange(0, block_pairs)
    if wide_coordinates:
        pair_lane = pair_lane.to(tl.int64)
        pairs = tl.cast(pairs, tl.int64)
        chunk_tokens = tl.cast(chunk_tokens, tl.int64)
    blocks = tl.cdiv(pairs, block_pairs)
    acc = tl.zeros((block_channels, block_hidden), tl.float32)
    for block in range(part * blocks // parts, (part + 1) * blocks // parts):
        pair = block * block_pairs + pair_lane
        batch = pair // (chunk_tokens * tokens)
        query = pair // tokens % chunk_tokens
        key = pair % tokens
        upstream = tl.load(
            upstream_ptr + pair[None, :].to(tl.int64) * channels + channel[:, None],
            mask=(pair[None, :] < pairs) & (channel[:, None] < channels),
            other=0.0,
        )
        native = (
            batch[:, None].to(tl.int64) * outer_batch_stride
            + query[:, None].to(tl.int64) * outer_row_stride
            + (feature[None, :] // hidden_side).to(tl.int64) * tokens * hidden_side
            + key[:, None].to(tl.int64) * hidden_side
            + feature[None, :] % hidden_side
        )
        outer = tl.load(
            outer_ptr + native,
            mask=(pair[:, None] < pairs) & (feature[None, :] < hidden),
            other=0.0,
        )
        if count_ptr is not None:
            count = tl.load(count_ptr + pair * count_stride, mask=pair < pairs, other=1.0)
            inverse_count = 1.0 / tl.maximum(count, 1.0)
            outer = outer.to(tl.float32) * inverse_count[:, None]
        outer = outer.to(upstream.dtype)
        if input_precision == "tf32":
            upstream = round_tf32(upstream)
            outer = round_tf32(outer)
        acc += tl.dot(upstream, outer, input_precision=input_precision)
    offsets = part.to(tl.int64) * channels * hidden + channel[:, None].to(tl.int64) * hidden + feature[None, :]
    tl.store(partial_ptr + offsets, acc, mask=(channel[:, None] < channels) & (feature[None, :] < hidden))


@triton.jit
def _project_outer_mean_backward_pair_operands(
    upstream_ptr,
    weight_ptr,
    pair_offsets,
    pair_mask,
    hidden_offsets,
    hidden_mask,
    channel_offsets,
    channels: tl.constexpr,
    hidden: tl.constexpr,
):
    channel_mask = channel_offsets < channels
    upstream = tl.load(
        upstream_ptr + pair_offsets[:, None] * channels + channel_offsets[None, :],
        mask=pair_mask[:, None] & channel_mask[None, :],
        other=0.0,
    )
    weight = tl.load(
        weight_ptr + channel_offsets[:, None].to(tl.int64) * hidden + hidden_offsets[None, :],
        mask=channel_mask[:, None] & hidden_mask[None, :],
        other=0.0,
    )
    return upstream, weight


@triton.jit
def _project_outer_mean_backward_pair(
    upstream_ptr,
    weight_ptr,
    count_ptr,
    out_ptr,
    total_chunk_pairs,
    chunk_tokens,
    tokens,
    hidden: tl.constexpr,
    hidden_side: tl.constexpr,
    channels: tl.constexpr,
    block_pairs: tl.constexpr,
    block_hidden: tl.constexpr,
    block_channels: tl.constexpr,
    row_aligned: tl.constexpr,
    flat_grid: tl.constexpr,
    input_precision: tl.constexpr,
    ada_panel: tl.constexpr,
    count_stride: tl.constexpr = 1,
) -> None:
    lane = tl.arange(0, block_pairs).to(tl.int64)
    if row_aligned:
        row_j = tl.program_id(0).to(tl.int64) * block_pairs + lane
        pair_row = tl.program_id(1).to(tl.int64)
        pair_offsets = pair_row * tokens + row_j
        hidden_program = tl.program_id(2)
        pair_mask = row_j < tokens
        native_pair_base = pair_row * tokens * hidden + row_j * hidden_side
    else:
        if flat_grid:
            hidden_tiles: tl.constexpr = tl.cdiv(hidden, block_hidden)
            tile = tl.program_id(1).to(tl.int64) * tl.num_programs(0) + tl.program_id(0)
            pair_block = tile // hidden_tiles
            hidden_program = tile % hidden_tiles
        else:
            pair_block = tl.program_id(0).to(tl.int64)
            hidden_program = tl.program_id(1)
        pair_offsets = pair_block * block_pairs + lane
        pair_mask = pair_offsets < total_chunk_pairs
        if ada_panel:
            pair_row = pair_offsets.to(tl.uint64) // tl.cast(tokens, tl.uint64)
            row_j = pair_offsets - pair_row.to(tl.int64) * tokens
            native_pair_base = pair_offsets * hidden - row_j * (hidden - hidden_side)
        else:
            batch = pair_offsets // chunk_tokens // tokens
            pair_in_batch = pair_offsets - batch * chunk_tokens * tokens
            local_i = pair_in_batch // tokens
            row_j = pair_in_batch - local_i * tokens
            native_pair_base = (batch * chunk_tokens + local_i).to(tl.int64) * tokens * hidden + row_j.to(
                tl.int64
            ) * hidden_side
    hidden_offsets = hidden_program.to(tl.int64) * block_hidden + tl.arange(0, block_hidden).to(tl.int64)
    hidden_mask = hidden_offsets < hidden

    acc = tl.zeros((block_pairs, block_hidden), tl.float32)
    if ada_panel:
        panel_channels: tl.constexpr = 16 * block_channels
        for panel_index in range(triton.cdiv(channels, panel_channels)):
            panel_start = tl.cast(panel_index, tl.int64) * panel_channels
            panel = tl.zeros((block_pairs, block_hidden), tl.float32)
            panel_size = tl.minimum(channels - panel_start, panel_channels).to(tl.int32)
            for tile_start in range(0, panel_size, block_channels):
                channel_offsets = panel_start + tile_start + tl.arange(0, block_channels)
                upstream, weight = _project_outer_mean_backward_pair_operands(
                    upstream_ptr,
                    weight_ptr,
                    pair_offsets,
                    pair_mask,
                    hidden_offsets,
                    hidden_mask,
                    channel_offsets,
                    channels,
                    hidden,
                )
                if input_precision == "tf32":
                    upstream = round_tf32(upstream)
                    weight = round_tf32(weight)
                panel += tl.dot(upstream, weight, out_dtype=tl.float32, input_precision=input_precision)
            # Round the sum of MMA panels with a separate FP32 addition.
            acc = libdevice.add_rn(acc, panel)
    else:
        for channel_start in range(0, tile_loop_bound(channels, block_channels), block_channels):
            channel_offsets = channel_start + tl.arange(0, block_channels)
            upstream, weight = _project_outer_mean_backward_pair_operands(
                upstream_ptr,
                weight_ptr,
                pair_offsets,
                pair_mask,
                hidden_offsets,
                hidden_mask,
                channel_offsets,
                channels,
                hidden,
            )
            if input_precision == "tf32":
                upstream = round_tf32(upstream)
                weight = round_tf32(weight)
            acc += tl.dot(upstream, weight, out_dtype=tl.float32, input_precision=input_precision)

    if count_ptr is not None:
        count = tl.load(count_ptr + pair_offsets * count_stride, mask=pair_mask, other=1.0)
        acc *= (1.0 / tl.maximum(count, 1.0))[:, None]
    else:
        acc = acc.to(weight_ptr.dtype.element_ty)
    hidden_left = hidden_offsets // hidden_side
    hidden_right = hidden_offsets - hidden_left * hidden_side
    native_offsets = native_pair_base[:, None] + hidden_left[None, :] * tokens * hidden_side + hidden_right[None, :]
    tl.store(out_ptr + native_offsets, acc, mask=pair_mask[:, None] & hidden_mask[None, :])


@triton.jit
def _strided_bmm(
    a_ptr,
    b_ptr,
    c_ptr,
    bias_ptr,
    batch_size,
    M,
    N,
    K,
    a_stride_b,
    a_stride_m,
    a_stride_k,
    b_stride_b,
    b_stride_k,
    b_stride_n,
    c_stride_b,
    c_stride_m,
    c_stride_n,
    dot_dtype: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    input_precision: tl.constexpr,
    fp16_acc: tl.constexpr,
    accumulate: tl.constexpr,
    has_bias: tl.constexpr,
    program_start=None,
) -> None:
    tile_id = paged_program_id(program_start)
    m_tiles = tl.cdiv(tl.cast(M, tl.int64), block_m)
    n_tiles = tl.cdiv(tl.cast(N, tl.int64), block_n)
    mn_tiles = m_tiles * n_tiles
    batch = tile_id // mn_tiles
    if batch >= batch_size:
        return
    local = tile_id - batch * mn_tiles
    m_tile = local // n_tiles
    n_tile = local - m_tile * n_tiles
    m_tile, n_tile = tl.swizzle2d(m_tile, n_tile, m_tiles, n_tiles, 8)

    m_offs = m_tile * block_m + tl.arange(0, block_m).to(tl.int64)
    n_offs = n_tile * block_n + tl.arange(0, block_n).to(tl.int64)
    m_mask = m_offs < M
    n_mask = n_offs < N

    a_batch = a_ptr + batch * a_stride_b
    b_batch = b_ptr + batch * b_stride_b
    acc_ty: tl.constexpr = tl.float16 if fp16_acc else tl.float32
    acc = tl.zeros((block_m, block_n), dtype=acc_ty)
    k_lanes = tl.arange(0, block_k).to(tl.int64)

    for k_start in range(0, tl.cast(K, tl.int64), block_k):
        k_offs = k_start + k_lanes
        k_mask = k_offs < K
        lhs = tl.load(
            a_batch + m_offs[:, None] * a_stride_m + k_offs[None, :] * a_stride_k,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(dot_dtype)
        rhs = tl.load(
            b_batch + k_offs[:, None] * b_stride_k + n_offs[None, :] * b_stride_n,
            mask=k_mask[:, None] & n_mask[None, :],
            other=0.0,
        ).to(dot_dtype)
        if input_precision == "tf32":
            lhs = round_tf32(lhs)
            rhs = round_tf32(rhs)
        acc = tl.dot(lhs, rhs, acc, input_precision=input_precision, out_dtype=acc_ty)

    if has_bias:
        bias = tl.load(bias_ptr + n_offs, mask=n_mask, other=0.0).to(acc_ty)
        acc += bias[None, :]

    c_offs = c_ptr + batch * c_stride_b + m_offs[:, None] * c_stride_m + n_offs[None, :] * c_stride_n
    out_mask = m_mask[:, None] & n_mask[None, :]
    if accumulate:
        prev = tl.load(c_offs, mask=out_mask, other=0.0).to(acc_ty)
        acc += prev
    tl.store(c_offs, acc, mask=out_mask)


@triton.jit
def _segmented_project_epilogue_forward(
    features_ptr,
    weight_ptr,
    count_ptr,
    bias_ptr,
    output_ptr,
    rows,
    channels,
    hidden_squared,
    denominator_eps: tl.constexpr,
    divide_before_projection: tl.constexpr,
    clamp_denominator: tl.constexpr,
    has_bias: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    input_precision: tl.constexpr,
    fp16_acc: tl.constexpr,
    program_start=None,
) -> None:
    tile_id = paged_program_id(program_start)
    n_tiles = tl.cdiv(tl.cast(channels, tl.int64), block_n)
    m_tile = tile_id // n_tiles
    n_tile = tile_id - m_tile * n_tiles
    m_offs = m_tile * block_m + tl.arange(0, block_m).to(tl.int64)
    n_offs = n_tile * block_n + tl.arange(0, block_n).to(tl.int64)
    m_mask = m_offs < rows
    n_mask = n_offs < channels

    proj_ty: tl.constexpr = weight_ptr.dtype.element_ty
    acc_ty: tl.constexpr = tl.float16 if fp16_acc else tl.float32
    acc = tl.zeros((block_m, block_n), dtype=acc_ty)
    k_lanes = tl.arange(0, block_k).to(tl.int64)

    for k_start in range(0, tl.cast(hidden_squared, tl.int64), block_k):
        k_offs = k_start + k_lanes
        k_mask = k_offs < hidden_squared
        lhs = tl.load(
            features_ptr + m_offs[:, None] * hidden_squared + k_offs[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(proj_ty)
        w_tile = tl.load(
            weight_ptr + n_offs[:, None] * hidden_squared + k_offs[None, :],
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        rhs = tl.trans(w_tile)
        if input_precision == "tf32":
            lhs = round_tf32(lhs)
            rhs = round_tf32(rhs)
        acc = tl.dot(lhs, rhs, acc, input_precision=input_precision, out_dtype=acc_ty)

    output = acc.to(output_ptr.dtype.element_ty).to(tl.float32)
    if has_bias:
        bias = tl.load(bias_ptr + n_offs, mask=n_mask, other=0.0).to(tl.float32)
        output += bias[None, :]
    if not divide_before_projection:
        count = tl.load(count_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)
        denominator = count + denominator_eps
        if clamp_denominator:
            denominator = tl.maximum(denominator, 1.0)
        output = tl.div_rn(output, denominator[:, None])
    tl.store(
        output_ptr + m_offs[:, None] * channels + n_offs[None, :],
        output,
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit
def _segmented_outer_product_mean_activation_backward_chunk(
    activation_ptr,
    grad_pair_ptr,
    grad_activation_ptr,
    chunks_ptr,
    descriptor_start,
    descriptor_end,
    hidden_channels: tl.constexpr,
    num_programs: tl.constexpr,
    block_rows: tl.constexpr,
    block_columns: tl.constexpr,
    block_reduction: tl.constexpr,
    input_precision: tl.constexpr,
    fp16_acc: tl.constexpr,
    transpose: tl.constexpr,
) -> None:
    hidden_squared: tl.constexpr = hidden_channels * hidden_channels
    tile_index = tl.program_id(0).to(tl.int64)
    last_problem_end = tile_index * 0
    workspace_start = tile_index * 0
    row_lanes = tl.arange(0, block_rows).to(tl.int64)
    col_lanes = tl.arange(0, block_columns).to(tl.int64)
    red_lanes = tl.arange(0, block_reduction).to(tl.int64)
    dot_ty: tl.constexpr = activation_ptr.dtype.element_ty
    acc_ty: tl.constexpr = tl.float16 if fp16_acc else tl.float32

    for descriptor in range(descriptor_start, descriptor_end):
        base = descriptor * 8
        msa_start = tl.load(chunks_ptr + base + 1).to(tl.int64)
        msa_depth = tl.load(chunks_ptr + base + 2).to(tl.int64)
        tokens = tl.load(chunks_ptr + base + 3).to(tl.int64)
        query_start = tl.load(chunks_ptr + base + 4).to(tl.int64)
        query_count = tl.load(chunks_ptr + base + 5).to(tl.int64)
        pair_count = tl.load(chunks_ptr + base + 7).to(tl.int64)
        width = tokens * hidden_channels
        query_width = query_count * hidden_channels
        out_cols = width if transpose else query_width
        red_extent = query_width if transpose else width
        row_tiles = tl.cdiv(msa_depth, block_rows)
        col_tiles = tl.cdiv(out_cols, block_columns)
        problem_end = last_problem_end + row_tiles * col_tiles

        while tile_index >= last_problem_end and tile_index < problem_end:
            local_tile = tile_index - last_problem_end
            row_tile = local_tile // col_tiles
            col_tile = local_tile - row_tile * col_tiles
            rows = row_tile * block_rows + row_lanes
            cols = col_tile * block_columns + col_lanes
            row_mask = rows < msa_depth
            col_mask = cols < out_cols
            acc = tl.zeros((block_rows, block_columns), dtype=acc_ty)
            act_row_base = activation_ptr + msa_start * hidden_channels + rows[:, None] * width
            if transpose:
                act_row_base += query_start * hidden_channels
            pair_base = grad_pair_ptr + workspace_start * hidden_squared

            for red_start in range(0, red_extent, block_reduction):
                reds = red_start + red_lanes
                red_mask = reds < red_extent
                lhs = tl.load(
                    act_row_base + reds[None, :],
                    mask=row_mask[:, None] & red_mask[None, :],
                    other=0.0,
                ).to(dot_ty)
                if transpose:
                    rhs = tl.load(
                        pair_base + reds[:, None] * width + cols[None, :],
                        mask=red_mask[:, None] & col_mask[None, :],
                        other=0.0,
                    ).to(dot_ty)
                else:
                    rhs_t = tl.load(
                        pair_base + cols[:, None] * width + reds[None, :],
                        mask=col_mask[:, None] & red_mask[None, :],
                        other=0.0,
                    ).to(dot_ty)
                    rhs = tl.trans(rhs_t)
                if input_precision == "tf32":
                    lhs = round_tf32(lhs)
                    rhs = round_tf32(rhs)
                acc = tl.dot(lhs, rhs, acc, input_precision=input_precision, out_dtype=acc_ty)

            out_col_offset = cols if transpose else query_start * hidden_channels + cols
            out_ptrs = (
                grad_activation_ptr + msa_start * hidden_channels + rows[:, None] * width + out_col_offset[None, :]
            )
            out_mask = row_mask[:, None] & col_mask[None, :]
            if transpose:
                prev = tl.load(out_ptrs, mask=out_mask, other=0.0).to(tl.float32)
                tl.store(out_ptrs, prev + acc.to(tl.float32), mask=out_mask)
            else:
                tl.store(out_ptrs, acc, mask=out_mask)
            tile_index += num_programs

        workspace_start += pair_count
        last_problem_end = problem_end


@triton.jit
def _outer_descriptor(
    source, msa_start, depth, width, hidden: tl.constexpr, block_k: tl.constexpr, block_n: tl.constexpr
):
    # Empty segments execute no loads but still need a legal descriptor.
    width = tl.maximum(width, hidden)
    return tl.make_tensor_descriptor(
        source + msa_start * hidden,
        shape=[tl.maximum(depth, 1).to(tl.int32), width.to(tl.int32)],
        strides=[width, 1],
        block_shape=[block_k, block_n],
    )


@triton.jit
def _segmented_outer_product_mean_outer_query_chunk(
    left_ptr,
    right_ptr,
    count_ptr,
    output_ptr,
    chunks_ptr,
    descriptor_start,
    descriptor_end,
    hidden_channels: tl.constexpr,
    num_programs: tl.constexpr,
    block_rows: tl.constexpr,
    block_columns: tl.constexpr,
    block_reduction: tl.constexpr,
    input_precision: tl.constexpr,
    pipeline_stages: tl.constexpr,
    USE_TMA: tl.constexpr,
) -> None:
    tile_index = tl.program_id(0).to(tl.int64)
    last_problem_end = tile_index * 0
    workspace_start = tile_index * 0
    rows_lane = tl.arange(0, block_rows).to(tl.int64)
    columns_lane = tl.arange(0, block_columns).to(tl.int64)
    reduction_lane = tl.arange(0, block_reduction).to(tl.int64)
    for descriptor in range(descriptor_start, descriptor_end):
        base = descriptor * 8
        msa_start = tl.load(chunks_ptr + base + 1).to(tl.int64)
        msa_depth = tl.load(chunks_ptr + base + 2).to(tl.int64)
        tokens = tl.load(chunks_ptr + base + 3).to(tl.int64)
        query_start = tl.load(chunks_ptr + base + 4).to(tl.int64)
        query_count = tl.load(chunks_ptr + base + 5).to(tl.int64)
        pair_count = tl.load(chunks_ptr + base + 7).to(tl.int64)
        row_extent = query_count * hidden_channels
        column_extent = tokens * hidden_channels
        column_tiles = tl.cdiv(column_extent, block_columns)
        row_tiles = tl.cdiv(row_extent, block_rows)
        problem_end = last_problem_end + row_tiles * column_tiles

        if USE_TMA:
            left_desc = _outer_descriptor(
                left_ptr, msa_start, msa_depth, column_extent, hidden_channels, block_reduction, block_rows
            )
            right_desc = _outer_descriptor(
                right_ptr, msa_start, msa_depth, column_extent, hidden_channels, block_reduction, block_columns
            )

        while tile_index >= last_problem_end and tile_index < problem_end:
            local_tile = tile_index - last_problem_end
            if USE_TMA:
                # Reuse the full key panel across nearby CTAs for bounded query waves.
                column_tile = local_tile // row_tiles
                row_tile = local_tile - column_tile * row_tiles
            else:
                row_tile = local_tile // column_tiles
                column_tile = local_tile - row_tile * column_tiles
            rows = row_tile * block_rows + rows_lane
            columns = column_tile * block_columns + columns_lane
            row_mask = rows < row_extent
            column_mask = columns < column_extent
            accumulator = tl.zeros((block_rows, block_columns), dtype=tl.float32)
            global_rows = query_start * hidden_channels + rows
            for reduction_start in tl.range(
                0,
                msa_depth,
                block_reduction,
                num_stages=pipeline_stages,
            ):
                if USE_TMA:
                    left = left_desc.load(
                        [
                            reduction_start.to(tl.int32),
                            (query_start * hidden_channels + row_tile * block_rows).to(tl.int32),
                        ]
                    ).T
                    right = right_desc.load([reduction_start.to(tl.int32), (column_tile * block_columns).to(tl.int32)])
                    accumulator = tl.dot(left, right, accumulator, input_precision=input_precision)
                else:
                    reduction = reduction_start + reduction_lane
                    reduction_mask = reduction < msa_depth
                    left = tl.load(
                        left_ptr
                        + msa_start * hidden_channels
                        + reduction[None, :] * column_extent
                        + global_rows[:, None],
                        mask=row_mask[:, None] & reduction_mask[None, :],
                        other=0.0,
                    )
                    right = tl.load(
                        right_ptr + msa_start * hidden_channels + reduction[:, None] * column_extent + columns[None, :],
                        mask=reduction_mask[:, None] & column_mask[None, :],
                        other=0.0,
                    )
                    if input_precision == "tf32":
                        left = round_tf32(left)
                        right = round_tf32(right)
                    accumulator += tl.dot(left, right, input_precision=input_precision)

            query = rows // hidden_channels
            left_channel = rows - query * hidden_channels
            key = columns // hidden_channels
            right_channel = columns - key * hidden_channels
            pair = workspace_start + query[:, None] * tokens + key[None, :]
            feature = left_channel[:, None] * hidden_channels + right_channel[None, :]
            output_mask = row_mask[:, None] & column_mask[None, :]
            if count_ptr is not None:
                count = tl.load(count_ptr + pair, mask=output_mask, other=1.0)
                accumulator = accumulator.to(left_ptr.dtype.element_ty).to(tl.float32) / tl.maximum(count, 1.0)
            tl.store(
                output_ptr + pair * hidden_channels * hidden_channels + feature,
                accumulator,
                mask=output_mask,
            )
            tile_index += num_programs
        workspace_start += pair_count
        last_problem_end = problem_end


@triton.jit
def _segmented_outer_product_mean_count_query_chunk(
    mask_ptr,
    output_ptr,
    chunks_ptr,
    descriptor_start,
    descriptor_end,
    num_programs: tl.constexpr,
    block_rows: tl.constexpr,
    block_columns: tl.constexpr,
    block_reduction: tl.constexpr,
    input_precision: tl.constexpr,
    pipeline_stages: tl.constexpr,
) -> None:
    mask_type: tl.constexpr = mask_ptr.dtype.element_ty
    dot_dtype: tl.constexpr = (
        tl.bfloat16
        if mask_type == tl.bfloat16
        else tl.float16 if mask_type == tl.float16 or mask_type == tl.int1 else tl.float32
    )
    tile_index = tl.program_id(0).to(tl.int64)
    last_problem_end = tile_index * 0
    workspace_start = tile_index * 0
    row_lanes = tl.arange(0, block_rows).to(tl.int64)
    column_lanes = tl.arange(0, block_columns).to(tl.int64)
    reduction_lanes = tl.arange(0, block_reduction).to(tl.int64)
    for descriptor in range(descriptor_start, descriptor_end):
        base = descriptor * 8
        msa_start = tl.load(chunks_ptr + base + 1).to(tl.int64)
        msa_depth = tl.load(chunks_ptr + base + 2).to(tl.int64)
        tokens = tl.load(chunks_ptr + base + 3).to(tl.int64)
        query_start = tl.load(chunks_ptr + base + 4).to(tl.int64)
        query_count = tl.load(chunks_ptr + base + 5).to(tl.int64)
        pair_count = tl.load(chunks_ptr + base + 7).to(tl.int64)
        column_tiles = tl.cdiv(tokens, block_columns)
        problem_end = last_problem_end + tl.cdiv(query_count, block_rows) * column_tiles

        while tile_index >= last_problem_end and tile_index < problem_end:
            local_tile = tile_index - last_problem_end
            row_tile = local_tile // column_tiles
            column_tile = local_tile - row_tile * column_tiles
            rows = row_tile * block_rows + row_lanes
            columns = column_tile * block_columns + column_lanes
            row_mask = rows < query_count
            column_mask = columns < tokens
            accumulator = tl.zeros((block_rows, block_columns), dtype=tl.float32)
            global_rows = query_start + rows
            for reduction_start in tl.range(
                0,
                msa_depth,
                block_reduction,
                num_stages=pipeline_stages,
            ):
                reduction = reduction_start + reduction_lanes
                reduction_mask = reduction < msa_depth
                left = tl.load(
                    mask_ptr + msa_start + reduction[None, :] * tokens + global_rows[:, None],
                    mask=row_mask[:, None] & reduction_mask[None, :],
                    other=0,
                ).to(dot_dtype)
                right = tl.load(
                    mask_ptr + msa_start + reduction[:, None] * tokens + columns[None, :],
                    mask=reduction_mask[:, None] & column_mask[None, :],
                    other=0,
                ).to(dot_dtype)
                if input_precision == "tf32":
                    left = round_tf32(left)
                    right = round_tf32(right)
                accumulator = tl.dot(left, right, accumulator, input_precision=input_precision)
            tl.store(
                output_ptr + workspace_start + rows[:, None] * tokens + columns[None, :],
                accumulator,
                mask=row_mask[:, None] & column_mask[None, :],
            )
            tile_index += num_programs
        workspace_start += pair_count
        last_problem_end = problem_end


@triton.jit
def _segmented_outer_product_mean_pair_backward_chunk(
    upstream_ptr,
    weight_ptr,
    count_ptr,
    grad_pair_native_ptr,
    chunks_ptr,
    descriptor_start,
    descriptor_end,
    hidden_channels: tl.constexpr,
    output_channels: tl.constexpr,
    num_programs: tl.constexpr,
    block_pairs: tl.constexpr,
    block_hidden: tl.constexpr,
    block_output: tl.constexpr,
    input_precision: tl.constexpr,
) -> None:
    hidden_squared: tl.constexpr = hidden_channels * hidden_channels
    tile_index = tl.program_id(0).to(tl.int64)
    last_problem_end = tile_index * 0
    workspace_start = tile_index * 0
    pair_lanes = tl.arange(0, block_pairs)
    hidden_lanes = tl.arange(0, block_hidden)
    output_lanes = tl.arange(0, block_output).to(tl.int64)
    hidden_blocks: tl.constexpr = tl.cdiv(hidden_squared, block_hidden)
    for descriptor in range(descriptor_start, descriptor_end):
        base = descriptor * 8
        tokens = tl.load(chunks_ptr + base + 3).to(tl.int64)
        pair_count = tl.load(chunks_ptr + base + 7).to(tl.int64)
        problem_end = last_problem_end + tl.cdiv(pair_count, block_pairs) * hidden_blocks

        while tile_index >= last_problem_end and tile_index < problem_end:
            local_tile = tile_index - last_problem_end
            pair_block = local_tile // hidden_blocks
            hidden_block = local_tile - pair_block * hidden_blocks
            pair_local = pair_block * block_pairs + pair_lanes
            primary_local = pair_local // tokens
            secondary = pair_local - primary_local * tokens
            hidden = hidden_block * block_hidden + hidden_lanes
            pair_mask = pair_local < pair_count
            hidden_mask = hidden < hidden_squared
            primary_channel = hidden // hidden_channels
            secondary_channel = hidden - primary_channel * hidden_channels
            pair_index = workspace_start + pair_local
            accumulator = tl.zeros((block_pairs, block_hidden), dtype=tl.float32)
            for output_start in range(0, tile_loop_bound(output_channels, block_output), block_output):
                output = output_start + output_lanes
                output_mask = output < output_channels
                upstream = tl.load(
                    upstream_ptr + pair_index[:, None] * output_channels + output[None, :],
                    mask=pair_mask[:, None] & output_mask[None, :],
                    other=0.0,
                )
                weight = tl.load(
                    weight_ptr + output[:, None] * hidden_squared + hidden[None, :],
                    mask=output_mask[:, None] & hidden_mask[None, :],
                    other=0.0,
                )
                if input_precision == "tf32":
                    upstream = round_tf32(upstream)
                    weight = round_tf32(weight)
                accumulator += tl.dot(upstream, weight, input_precision=input_precision)

            native_row = primary_local[:, None] * hidden_channels + primary_channel[None, :]
            native_column = secondary[:, None] * hidden_channels + secondary_channel[None, :]
            native_offset = workspace_start * hidden_squared + native_row * tokens * hidden_channels + native_column
            if count_ptr is not None:
                count = tl.load(count_ptr + pair_index, mask=pair_mask, other=1.0)
                accumulator *= (1.0 / tl.maximum(count, 1.0))[:, None]
            else:
                accumulator = accumulator.to(weight_ptr.dtype.element_ty)
            tl.store(
                grad_pair_native_ptr + native_offset,
                accumulator,
                mask=pair_mask[:, None] & hidden_mask[None, :],
            )
            tile_index += num_programs
        workspace_start += pair_count
        last_problem_end = problem_end


@triton.jit
def _segmented_outer_product_mean_mask_chunk(
    grad_count_ptr,
    mask_ptr,
    grad_mask_ptr,
    chunks_ptr,
    descriptor_start,
    descriptor_end,
    num_programs: tl.constexpr,
    block_rows: tl.constexpr,
    block_reduction: tl.constexpr,
    columns_from_queries: tl.constexpr,
) -> None:
    work = tl.program_id(0).to(tl.int64)
    last_problem_end = work * 0
    workspace_start = work * 0
    rows = tl.arange(0, block_rows).to(tl.int64)
    lanes = tl.arange(0, block_reduction).to(tl.int64)
    dtype: tl.constexpr = grad_count_ptr.dtype.element_ty
    for descriptor in range(descriptor_start, descriptor_end):
        base = descriptor * 8
        msa_start = tl.load(chunks_ptr + base + 1).to(tl.int64)
        msa_depth = tl.load(chunks_ptr + base + 2).to(tl.int64)
        tokens = tl.load(chunks_ptr + base + 3).to(tl.int64)
        primary_start = tl.load(chunks_ptr + base + 4).to(tl.int64)
        primary_count = tl.load(chunks_ptr + base + 5).to(tl.int64)
        pair_count = tl.load(chunks_ptr + base + 7).to(tl.int64)
        primary_extent = tokens if columns_from_queries else primary_count
        reduction_extent = primary_count if columns_from_queries else tokens
        problem_end = last_problem_end + tl.cdiv(msa_depth * primary_extent, block_rows)
        while work >= last_problem_end and work < problem_end:
            local_work = (work - last_problem_end) * block_rows + rows
            active = local_work < msa_depth * primary_extent
            sequence = local_work // primary_extent
            primary = local_work - sequence * primary_extent
            accumulator = tl.zeros((block_rows, block_reduction), dtype)
            for reduction_start in range(0, reduction_extent, block_reduction):
                reduction = reduction_start + lanes
                reduction_mask = active[:, None] & (reduction < reduction_extent)[None, :]
                if columns_from_queries:
                    count_offset = reduction[None, :] * tokens + primary[:, None]
                    mask_reduction = primary_start + reduction
                else:
                    count_offset = primary[:, None] * tokens + reduction[None, :]
                    mask_reduction = reduction
                grad_count = tl.load(grad_count_ptr + workspace_start + count_offset, reduction_mask, other=0.0).to(
                    dtype
                )
                other_mask = tl.load(
                    mask_ptr + msa_start + sequence[:, None] * tokens + mask_reduction[None, :],
                    reduction_mask,
                    other=0.0,
                ).to(tl.float32)
                accumulator += grad_count * other_mask.to(dtype)
            output = msa_start + sequence * tokens + primary
            if not columns_from_queries:
                output += primary_start
            contribution = tl.sum(accumulator, axis=1)
            contribution += tl.load(grad_mask_ptr + output, mask=active, other=0.0).to(dtype)
            tl.store(grad_mask_ptr + output, contribution, mask=active)
            work += num_programs
        workspace_start += pair_count
        last_problem_end = problem_end


@triton.jit
def _msa_projection_shifted_tile(msa_ptr, row_start, column, feature_stride, mask, origin):
    offsets = row_start[:, None] + column[None, :].to(tl.int64) * feature_stride
    values = tl.load(msa_ptr + offsets, mask=mask, other=0)
    return values.to(tl.float32) - origin[:, None]


@triton.jit
def _msa_projection_moments(
    msa_ptr,
    row_start,
    row_mask,
    origin,
    feature_stride,
    channels: tl.constexpr,
    eps: tl.constexpr,
    block_rows: tl.constexpr,
    block_columns: tl.constexpr,
):
    columns = tl.arange(0, block_columns)
    accumulator = tl.full((block_rows, block_columns), 0, tl.float32)
    for start in range(0, tile_loop_bound(channels, block_columns), block_columns):
        column = start + columns
        mask = row_mask[:, None] & (column[None, :] < channels)
        shifted = _msa_projection_shifted_tile(msa_ptr, row_start, column, feature_stride, mask, origin)
        accumulator += tl.where(mask, shifted, 0)
    mean = tl.sum(accumulator, axis=1) / channels
    accumulator = tl.full((block_rows, block_columns), 0, tl.float32)
    for start in range(0, tile_loop_bound(channels, block_columns), block_columns):
        column = start + columns
        mask = row_mask[:, None] & (column[None, :] < channels)
        shifted = _msa_projection_shifted_tile(msa_ptr, row_start, column, feature_stride, mask, origin)
        centered = tl.where(mask, shifted - mean[:, None], 0)
        accumulator += centered * centered
    return mean, tl.rsqrt(tl.sum(accumulator, axis=1) / channels + eps)


@triton.jit
def _msa_projection_normalization(
    msa_ptr,
    weight_ptr,
    bias_ptr,
    output_ptr,
    mean_ptr,
    rstd_ptr,
    rows,
    row_stride,
    feature_stride,
    channels: tl.constexpr,
    eps: tl.constexpr,
    save_stats: tl.constexpr,
    block_rows: tl.constexpr,
    block_columns: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * block_rows + tl.arange(0, block_rows)
    row_mask = row < rows
    row_start = row * row_stride
    origin = tl.load(msa_ptr + row_start, mask=row_mask, other=0).to(tl.float32)
    mean, rstd = _msa_projection_moments(
        msa_ptr, row_start, row_mask, origin, feature_stride, channels, eps, block_rows, block_columns
    )
    for start in range(0, tile_loop_bound(channels, block_columns), block_columns):
        column = start + tl.arange(0, block_columns)
        column_mask = column < channels
        mask = row_mask[:, None] & column_mask[None, :]
        shifted = _msa_projection_shifted_tile(msa_ptr, row_start, column, feature_stride, mask, origin)
        weight = tl.load(weight_ptr + column, mask=column_mask, other=0).to(tl.float32)
        bias = tl.load(bias_ptr + column, mask=column_mask, other=0).to(tl.float32)
        normalized = (shifted - mean[:, None]) * rstd[:, None] * weight[None, :] + bias[None, :]
        tl.store(output_ptr + row[:, None] * channels + column[None, :], normalized, mask=mask)
    if save_stats:
        tl.store(mean_ptr + row, mean, mask=row_mask)
        tl.store(rstd_ptr + row, rstd, mask=row_mask)


@triton.jit
def _msa_projection_normalization_backward(
    upstream_ptr,
    msa_ptr,
    weight_ptr,
    mean_ptr,
    rstd_ptr,
    grad_msa_ptr,
    partial_ptr,
    rows,
    row_stride,
    feature_stride,
    channels: tl.constexpr,
    eps: tl.constexpr,
    has_stats: tl.constexpr,
    need_msa: tl.constexpr,
    reuse_gradient: tl.constexpr,
    need_weight: tl.constexpr,
    need_bias: tl.constexpr,
    block_rows: tl.constexpr,
    block_columns: tl.constexpr,
):
    block = tl.program_id(0).to(tl.int64)
    row = block * block_rows + tl.arange(0, block_rows)
    row_mask = row < rows
    row_start = row * row_stride
    grad_start = row * channels
    if need_msa or need_weight:
        origin = tl.load(msa_ptr + row_start, mask=row_mask, other=0).to(tl.float32)
        if has_stats:
            mean = tl.load(mean_ptr + row, mask=row_mask, other=0)
            rstd = tl.load(rstd_ptr + row, mask=row_mask, other=0)
        else:
            mean, rstd = _msa_projection_moments(
                msa_ptr, row_start, row_mask, origin, feature_stride, channels, eps, block_rows, block_columns
            )
    if need_msa:
        gradient_sum = tl.full((block_rows, block_columns), 0, tl.float32)
        normalized_gradient_sum = tl.full((block_rows, block_columns), 0, tl.float32)
        for start in range(0, tile_loop_bound(channels, block_columns), block_columns):
            column = start + tl.arange(0, block_columns)
            column_mask = column < channels
            mask = row_mask[:, None] & column_mask[None, :]
            upstream = tl.load(upstream_ptr + grad_start[:, None] + column[None, :], mask=mask, other=0)
            weight = tl.load(weight_ptr + column, mask=column_mask, other=0).to(tl.float32)
            shifted = _msa_projection_shifted_tile(msa_ptr, row_start, column, feature_stride, mask, origin)
            normalized = (shifted - mean[:, None]) * rstd[:, None]
            scaled = upstream * weight[None, :]
            gradient_sum += tl.where(mask, scaled, 0)
            normalized_gradient_sum += tl.where(mask, scaled * normalized, 0)
        mean_gradient = tl.sum(gradient_sum, axis=1) / channels
        mean_normalized = tl.sum(normalized_gradient_sum, axis=1) / channels
        if reuse_gradient:
            tl.debug_barrier()

    for start in range(0, tile_loop_bound(channels, block_columns), block_columns):
        column = start + tl.arange(0, block_columns)
        column_mask = column < channels
        mask = row_mask[:, None] & column_mask[None, :]
        offsets = grad_start[:, None] + column[None, :]
        upstream = tl.load(upstream_ptr + offsets, mask=mask, other=0)
        if need_msa or need_weight:
            shifted = _msa_projection_shifted_tile(msa_ptr, row_start, column, feature_stride, mask, origin)
            normalized = (shifted - mean[:, None]) * rstd[:, None]
        if need_msa:
            weight = tl.load(weight_ptr + column, mask=column_mask, other=0).to(tl.float32)
            scaled = upstream * weight[None, :]
            result = (scaled - mean_gradient[:, None] - normalized * mean_normalized[:, None]) * rstd[:, None]
            tl.store(grad_msa_ptr + offsets, result, mask=mask)
        if need_weight:
            partial_weight = tl.sum(tl.where(mask, upstream * normalized, 0), axis=0)
            tl.store(partial_ptr + block * channels + column, partial_weight, mask=column_mask)
        if need_bias:
            partial_bias = tl.sum(upstream, axis=0)
            offset = need_weight * tl.cdiv(tl.cast(rows, tl.int64), block_rows) * channels
            tl.store(partial_ptr + offset + block * channels + column, partial_bias, mask=column_mask)


@triton.jit
def _segmented_outer_product_mean_count_vjp(
    upstream_ptr,
    projected_ptr,
    count_ptr,
    denominator_ptr,
    bias_ptr,
    output_ptr,
    rows,
    channels: tl.constexpr,
    denominator_eps: tl.constexpr,
    divide_before_projection: tl.constexpr,
    clamp_denominator: tl.constexpr,
    has_bias: tl.constexpr,
    block_rows: tl.constexpr,
    block_columns: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * block_rows + tl.arange(0, block_rows)
    column = tl.arange(0, block_columns)
    denominator = tl.load(denominator_ptr + row, row < rows, other=1.0)
    accumulator = tl.zeros((block_rows, block_columns), tl.float32)
    for start in range(0, tile_loop_bound(channels, block_columns), block_columns):
        feature = start + column
        offsets = row[:, None] * channels + feature[None, :]
        valid = (row[:, None] < rows) & (feature[None, :] < channels)
        upstream = tl.load(upstream_ptr + offsets, valid, other=0.0).to(tl.float32)
        projected = tl.load(projected_ptr + offsets, valid, other=0.0).to(tl.float32)
        if has_bias:
            projected += tl.load(bias_ptr + feature, feature < channels, other=0.0)[None, :].to(tl.float32)
        product = _count_vjp(upstream, projected, denominator[:, None], divide_before_projection)
        accumulator += tl.where(valid, product, 0.0)
    value = tl.sum(accumulator, axis=1)
    if divide_before_projection or clamp_denominator:
        count = tl.load(count_ptr + row, row < rows, other=0.0)
        raw_count = count if divide_before_projection else count + denominator_eps
        value = tl.where(raw_count >= 1.0, value, 0.0)
    tl.store(output_ptr + row, value, row < rows)
