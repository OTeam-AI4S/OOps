# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import triton
import triton.language as tl

from oops.core.triton import feature_tile_id, paged_program_id, round_tf32


@triton.jit
def _categorical_msa_projection(
    token_ptr,
    continuous_ptr,
    weight_ptr,
    output_ptr,
    rows,
    vocabulary_size,
    channels,
    block_rows: tl.constexpr,
    block_channels: tl.constexpr,
    feature_start=None,
    program_start=None,
    weight_layout=None,
) -> None:
    row_tile = paged_program_id(program_start)
    row_offsets = row_tile * block_rows + tl.arange(0, block_rows).to(tl.int64)
    channel_tile = feature_tile_id()
    if feature_start is not None:
        channel_tile += tl.cast(feature_start, tl.int64)
    channel_offsets = channel_tile * block_channels + tl.arange(0, block_channels).to(tl.int64)
    row_mask = row_offsets < rows
    channel_mask = channel_offsets < channels
    mask = row_mask[:, None] & channel_mask[None, :]

    token = tl.load(token_ptr + row_offsets, mask=row_mask, other=0).to(tl.int64)
    token_valid = (token >= 0) & (token < vocabulary_size)
    if weight_layout is None:
        channel_stride, input_stride = tl.cast(vocabulary_size, tl.int64) + 2, 1
    else:
        channel_stride, input_stride = tl.cast(weight_layout[0], tl.int64), tl.cast(weight_layout[1], tl.int64)
    weight_row = weight_ptr + channel_offsets * channel_stride
    first_offset = tl.cast(vocabulary_size, tl.int64) * input_stride
    second_offset = first_offset + input_stride
    # Gather token columns across the same weight row, then transpose for coalesced output.
    categorical = tl.trans(
        tl.load(
            weight_row[:, None] + token[None, :] * input_stride,
            mask=channel_mask[:, None] & (token_valid & row_mask)[None, :],
            other=0.0,
        )
    ).to(tl.float32)

    first = tl.load(continuous_ptr + row_offsets * 2, mask=row_mask, other=0.0).to(tl.float32)
    second = tl.load(continuous_ptr + row_offsets * 2 + 1, mask=row_mask, other=0.0).to(tl.float32)
    if weight_ptr.dtype.element_ty == tl.float32 and block_channels <= 32:
        first_weight = tl.load(weight_row[None, :] + first_offset, mask=mask, other=0.0).to(tl.float32)
        second_weight = tl.load(weight_row[None, :] + second_offset, mask=mask, other=0.0).to(tl.float32)
    else:
        first_weight = tl.load(weight_row + first_offset, mask=channel_mask, other=0.0).to(tl.float32)[None, :]
        second_weight = tl.load(weight_row + second_offset, mask=channel_mask, other=0.0).to(tl.float32)[None, :]
    output = categorical + first[:, None] * first_weight + second[:, None] * second_weight

    tl.store(output_ptr + row_offsets[:, None] * channels + channel_offsets[None, :], output, mask=mask)


@triton.jit
def _load_upstream(ptr, row, channel, row_mask, channel_mask, row_stride, channel_stride):
    # Omitted strides identify expanded views. Load each distinct value once per tile.
    zero = tl.full((), 0.0, ptr.dtype.element_ty)
    if row_stride is None:
        step = 0 if channel_stride is None else channel_stride
        values = tl.load(ptr + channel * step, mask=channel_mask, other=0.0)
        return tl.where(row_mask[:, None], values[None, :], zero)
    elif channel_stride is None:
        values = tl.load(ptr + row * row_stride, mask=row_mask, other=0.0)
        return tl.where(channel_mask[None, :], values[:, None], zero)
    else:
        return tl.load(
            ptr + row[:, None] * row_stride + channel[None, :] * channel_stride,
            mask=row_mask[:, None] & channel_mask[None, :],
            other=0.0,
        )


@triton.jit
def _categorical_msa_projection_backward_continuous(
    upstream_ptr,
    continuous_weight_ptr,
    output_ptr,
    rows,
    channels,
    upstream_row_stride,
    upstream_channel_stride,
    weight_row_stride,
    weight_col_stride,
    block_rows: tl.constexpr,
    block_channels: tl.constexpr,
    dot_precision: tl.constexpr,
    fp16_acc: tl.constexpr,
    program_start=None,
) -> None:
    row_tile = paged_program_id(program_start)
    row_offsets = row_tile * block_rows + tl.arange(0, block_rows).to(tl.int64)
    row_mask = row_offsets < rows
    col16 = tl.arange(0, 16)
    compute_ty: tl.constexpr = upstream_ptr.dtype.element_ty
    acc_ty: tl.constexpr = tl.float16 if fp16_acc else tl.float32
    zero = tl.full((), 0.0, compute_ty)
    acc = tl.zeros((block_rows, 16), dtype=acc_ty)

    for channel_start in range(0, tl.cast(channels, tl.int64), block_channels):
        channel_offsets = channel_start + tl.arange(0, block_channels).to(tl.int64)
        channel_mask = channel_offsets < channels
        u_tile = _load_upstream(
            upstream_ptr,
            row_offsets,
            channel_offsets,
            row_mask,
            channel_mask,
            upstream_row_stride,
            upstream_channel_stride,
        )
        w_base = continuous_weight_ptr + channel_offsets * weight_row_stride
        w0 = tl.load(w_base, mask=channel_mask, other=0.0)
        w1 = tl.load(w_base + weight_col_stride, mask=channel_mask, other=0.0)
        w_tile = tl.where(col16[None, :] == 0, w0[:, None], tl.where(col16[None, :] == 1, w1[:, None], zero))
        if dot_precision == "tf32":
            u_tile = round_tf32(u_tile)
            w_tile = round_tf32(w_tile)
        acc = tl.dot(u_tile, w_tile, acc, input_precision=dot_precision, out_dtype=acc_ty)

    rounded = acc.to(compute_ty).to(tl.float32)
    out0 = tl.sum(tl.where(col16[None, :] == 0, rounded, 0.0), axis=1)
    out1 = tl.sum(tl.where(col16[None, :] == 1, rounded, 0.0), axis=1)
    tl.store(output_ptr + row_offsets * 2, out0, mask=row_mask)
    tl.store(output_ptr + row_offsets * 2 + 1, out1, mask=row_mask)


@triton.jit
def _categorical_msa_projection_backward_weight(
    upstream_ptr,
    token_ptr,
    continuous_ptr,
    output_ptr,
    cont_output_ptr,
    rows,
    vocabulary_size,
    channels,
    num_splits,
    tables,
    upstream_row_stride,
    upstream_channel_stride,
    token_stride,
    cont_row_stride,
    cont_col_stride,
    block_rows: tl.constexpr,
    block_channels: tl.constexpr,
    dot_precision: tl.constexpr,
    feature_start=None,
    program_start=None,
) -> None:
    split_id = paged_program_id(program_start)
    channel_tile = feature_tile_id()
    if feature_start is not None:
        channel_tile += tl.cast(feature_start, tl.int64)
    channel_offsets = channel_tile * block_channels + tl.arange(0, block_channels).to(tl.int64)
    channel_mask = channel_offsets < channels

    col16 = tl.arange(0, 16)
    compute_ty: tl.constexpr = upstream_ptr.dtype.element_ty
    zero = tl.full((), 0.0, compute_ty)
    cont_acc = tl.zeros((block_channels, 16), dtype=tl.float32)

    total_row_tiles = tl.cdiv(tl.cast(rows, tl.int64), block_rows)
    # Keep adjacent lanes in one token bin contiguous in the split table.
    output_ptr += (split_id.to(tl.int64) % tables) * vocabulary_size * channels

    for tile in range(split_id, total_row_tiles, tl.cast(num_splits, tl.int64)):
        row_offsets = tile * block_rows + tl.arange(0, block_rows).to(tl.int64)
        row_mask = row_offsets < rows
        u_tile = _load_upstream(
            upstream_ptr,
            row_offsets,
            channel_offsets,
            row_mask,
            channel_mask,
            upstream_row_stride,
            upstream_channel_stride,
        )
        token = tl.load(token_ptr + row_offsets * token_stride, mask=row_mask, other=-1).to(tl.int64)
        token_valid = row_mask & (token >= 0) & (token < vocabulary_size)
        safe_token = tl.where(token_valid, token, 0)
        tl.atomic_add(
            output_ptr + safe_token[:, None] * channels + channel_offsets[None, :],
            u_tile.to(tl.float32),
            mask=token_valid[:, None] & channel_mask[None, :],
            sem="relaxed",
        )

        c0 = tl.load(continuous_ptr + row_offsets * cont_row_stride, mask=row_mask, other=0.0)
        c1 = tl.load(continuous_ptr + row_offsets * cont_row_stride + cont_col_stride, mask=row_mask, other=0.0)
        c_tile = tl.where(col16[None, :] == 0, c0[:, None], tl.where(col16[None, :] == 1, c1[:, None], zero))
        lhs = tl.trans(u_tile)
        rhs = c_tile
        if dot_precision == "tf32":
            lhs = round_tf32(lhs)
            rhs = round_tf32(rhs)
        cont_acc = tl.dot(lhs, rhs, cont_acc, input_precision=dot_precision)

    cont0 = tl.sum(tl.where(col16[None, :] == 0, cont_acc, 0.0), axis=1)
    cont1 = tl.sum(tl.where(col16[None, :] == 1, cont_acc, 0.0), axis=1)
    cont_base = cont_output_ptr + split_id * 2 * channels + channel_offsets
    tl.store(cont_base, cont0, mask=channel_mask)
    tl.store(cont_base + channels, cont1, mask=channel_mask)


@triton.jit
def _merge_weight_partials(
    categorical_ptr,
    continuous_ptr,
    output_ptr,
    vocabulary_size,
    channels,
    tables,
    num_splits,
    block_rows: tl.constexpr,
    block_channels: tl.constexpr,
    program_start=None,
) -> None:
    program = paged_program_id(program_start)
    channel_tiles = tl.cdiv(tl.cast(channels, tl.int64), block_channels)
    feature = program // channel_tiles
    col = program % channel_tiles * block_channels + tl.arange(0, block_channels)
    if feature < vocabulary_size:
        base = categorical_ptr + feature * channels
        stride = tl.cast(vocabulary_size, tl.int64) * channels
        count = tables
    else:
        base = continuous_ptr + (feature - vocabulary_size) * channels
        stride = 2 * tl.cast(channels, tl.int64)
        count = num_splits
    acc = tl.zeros((block_rows, block_channels), dtype=tl.float32)
    for start in range(0, count, block_rows):
        row = start + tl.arange(0, block_rows)
        active = (row[:, None] < count) & (col[None, :] < channels)
        acc += tl.load(base + row[:, None] * stride + col[None, :], mask=active, other=0.0)
    grad = tl.sum(acc, axis=0)
    tl.store(output_ptr + col * (tl.cast(vocabulary_size, tl.int64) + 2) + feature, grad, mask=col < channels)
