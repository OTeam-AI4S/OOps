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
    categorical = tl.load(
        weight_row[None, :] + token[:, None] * input_stride, mask=mask & token_valid[:, None], other=0.0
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
        u_tile = tl.load(
            upstream_ptr
            + row_offsets[:, None] * upstream_row_stride
            + channel_offsets[None, :] * upstream_channel_stride,
            mask=row_mask[:, None] & channel_mask[None, :],
            other=0.0,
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
    out_row_stride = tl.cast(vocabulary_size, tl.int64) + 2
    # Shard hot token bins across row splits to reduce inter-CTA atomic contention.
    output_ptr += (split_id.to(tl.int64) % tables) * channels * out_row_stride

    for tile in range(split_id, total_row_tiles, tl.cast(num_splits, tl.int64)):
        row_offsets = tile * block_rows + tl.arange(0, block_rows).to(tl.int64)
        row_mask = row_offsets < rows
        u_tile = tl.load(
            upstream_ptr
            + row_offsets[:, None] * upstream_row_stride
            + channel_offsets[None, :] * upstream_channel_stride,
            mask=row_mask[:, None] & channel_mask[None, :],
            other=0.0,
        )
        token = tl.load(token_ptr + row_offsets * token_stride, mask=row_mask, other=-1).to(tl.int64)
        token_valid = row_mask & (token >= 0) & (token < vocabulary_size)
        safe_token = tl.where(token_valid, token, 0)
        tl.atomic_add(
            output_ptr + channel_offsets[None, :] * out_row_stride + safe_token[:, None],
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
    cont_base = output_ptr + channel_offsets * out_row_stride + tl.cast(vocabulary_size, tl.int64)
    tl.atomic_add(cont_base, cont0, mask=channel_mask, sem="relaxed")
    tl.atomic_add(cont_base + 1, cont1, mask=channel_mask, sem="relaxed")
