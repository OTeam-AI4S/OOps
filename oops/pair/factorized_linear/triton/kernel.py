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

from oops.core.triton import feature_tile_id, negate_float_bits, paged_program_id, round_tf32, row_offset


@triton.jit
def _factorized_dot(left, right, input_precision: tl.constexpr, fp16_accumulation: tl.constexpr, accumulator):
    if input_precision == "tf32":
        left = round_tf32(left)
        right = round_tf32(right)
    if fp16_accumulation:
        return tl.dot(left, right, accumulator, input_precision=input_precision, out_dtype=tl.float16)
    return tl.dot(left, right, accumulator, input_precision=input_precision)


@triton.jit
def _strided_row_bases(
    rows,
    rank_mode: tl.constexpr,
    d1,
    d2,
    s0,
    s1,
    s2,
    extra_shape: tl.constexpr,
    extra_strides: tl.constexpr,
):
    if rank_mode == 0:
        return rows * 0
    if rank_mode == 1:
        return rows * s0
    if rank_mode == 2:
        return (rows // d1) * s0 + (rows % d1) * s1
    if rank_mode == 3:
        q = rows // d2
        return (q // d1) * s0 + (q % d1) * s1 + (rows % d2) * s2
    return row_offset(rows, extra_shape, extra_strides)


@triton.jit
def _load_strided_tile(
    ptr,
    row_bases,
    row_mask,
    cols,
    col_mask,
    col_stride,
    col_contiguous: tl.constexpr,
    is_negative: tl.constexpr,
    target_dtype: tl.constexpr,
):
    if col_contiguous:
        col_offsets = cols
    else:
        col_offsets = cols * col_stride
    tile = tl.load(
        ptr + row_bases[:, None] + col_offsets[None, :],
        mask=row_mask[:, None] & col_mask[None, :],
        other=0.0,
    )
    if is_negative:
        tile = negate_float_bits(tile)
    if tile.dtype != target_dtype:
        tile = tile.to(target_dtype)
    return tile


@triton.jit
def _pair_weight_column_offsets(
    pair_cols,
    pair_prefix_size,
    token_size_i64,
    pair_weight_layout: tl.constexpr,
):
    if pair_weight_layout == 0:
        return pair_cols
    if pair_weight_layout == 2:
        return pair_cols + 2 * token_size_i64
    return tl.where(pair_cols < pair_prefix_size, pair_cols, pair_cols + 2 * token_size_i64)


@triton.jit
def _factorized_linear_forward(
    pair_ptr,
    left_ptr,
    right_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    batch_size,
    tokens,
    pair_size,
    token_size,
    pair_prefix_size,
    channels,
    token_projection_stride,
    pair_weight_layout: tl.constexpr,  # 0 = prefix, 1 = split, 2 = suffix.
    has_bias: tl.constexpr,
    block_i: tl.constexpr,
    block_j: tl.constexpr,
    block_channels: tl.constexpr,
    block_reduction: tl.constexpr,
    input_precision: tl.constexpr,
    pair_negative: tl.constexpr,
    program_start=None,
) -> None:
    block_rows: tl.constexpr = block_i * block_j
    tile_id = paged_program_id(program_start)
    channel_block = feature_tile_id()
    tokens_i64 = tl.cast(tokens, tl.int64)
    tiles_i = tl.cdiv(tokens_i64, block_i)
    tiles_j = tl.cdiv(tokens_i64, block_j)
    tiles_per_batch = tiles_i * tiles_j
    batch = tile_id // tiles_per_batch
    rem = tile_id - batch * tiles_per_batch
    tile_i = rem // tiles_j
    tile_j = rem - tile_i * tiles_j

    i_offsets = tile_i * block_i + tl.arange(0, block_i).to(tl.int64)
    j_offsets = tile_j * block_j + tl.arange(0, block_j).to(tl.int64)
    in_batch = batch < batch_size
    i_mask = in_batch & (i_offsets < tokens_i64)
    j_mask = in_batch & (j_offsets < tokens_i64)

    lanes = tl.arange(0, block_rows).to(tl.int64)
    row_i = tile_i * block_i + (lanes // block_j)
    row_j = tile_j * block_j + (lanes % block_j)
    row_mask = in_batch & (row_i < tokens_i64) & (row_j < tokens_i64)
    rows = (batch * tokens_i64 + row_i) * tokens_i64 + row_j
    channel_offsets = channel_block * block_channels + tl.arange(0, block_channels).to(tl.int64)
    channel_mask = channel_offsets < channels

    token_size_i64 = tl.cast(token_size, tl.int64)
    packed_size = tl.cast(pair_size, tl.int64) + 2 * token_size_i64
    accumulator = tl.zeros((block_rows, block_channels), tl.float32)
    pair_row = pair_ptr + rows[:, None] * pair_size
    pair_weight_row = weight_ptr + channel_offsets[:, None].to(tl.int64) * packed_size
    if pair_weight_layout == 2:
        pair_weight_row += 2 * token_size_i64
    for reduction_start in range(0, pair_size, block_reduction):
        reduction = reduction_start + tl.arange(0, block_reduction)
        reduction_i64 = reduction.to(tl.int64)
        reduction_mask = reduction < pair_size
        if pair_weight_layout != 1:
            pair_weight_offsets = reduction_i64
        else:
            # Suffix pair columns skip both token blocks in the packed weight.
            pair_weight_offsets = tl.where(
                reduction < pair_prefix_size,
                reduction_i64,
                reduction_i64 + 2 * token_size_i64,
            )
        pair = tl.load(
            pair_row + reduction_i64[None, :],
            mask=row_mask[:, None] & reduction_mask[None, :],
            other=0.0,
        )
        weight = tl.load(
            pair_weight_row + pair_weight_offsets[None, :],
            mask=channel_mask[:, None] & reduction_mask[None, :],
            other=0.0,
        )
        if pair_negative:
            pair = negate_float_bits(pair)
        accumulator = _factorized_dot(pair.to(weight.dtype), tl.trans(weight), input_precision, False, accumulator)

    left = tl.load(
        left_ptr + (batch * tokens_i64 + i_offsets)[:, None] * token_projection_stride + channel_offsets[None, :],
        mask=i_mask[:, None] & channel_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    right = tl.load(
        right_ptr + (batch * tokens_i64 + j_offsets)[:, None] * token_projection_stride + channel_offsets[None, :],
        mask=j_mask[:, None] & channel_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    acc_tile = tl.reshape(accumulator, (block_i, block_j, block_channels))
    acc_tile = acc_tile + left[:, None, :] + right[None, :, :]
    accumulator = tl.reshape(acc_tile, (block_rows, block_channels))
    if has_bias:
        bias = tl.load(bias_ptr + channel_offsets, mask=channel_mask, other=0.0).to(tl.float32)
        accumulator += bias[None, :]

    tl.store(
        out_ptr + rows[:, None] * channels + channel_offsets[None, :],
        accumulator,
        mask=row_mask[:, None] & channel_mask[None, :],
    )


@triton.jit
def _factorized_grad_token_reduce(
    upstream_ptr,
    grad_left_ptr,
    grad_right_ptr,
    grad_left_fp32_ptr,
    batch_size,
    rows_i,
    rows_j,
    max_tokens,
    channels,
    batch_d1,
    batch_d2,
    batch_s0,
    batch_s1,
    batch_s2,
    stride_i,
    stride_j,
    stride_c,
    batch_rank_mode: tl.constexpr,
    batch_extra_shape: tl.constexpr,
    batch_extra_strides: tl.constexpr,
    col_contiguous: tl.constexpr,
    square: tl.constexpr,
    upstream_negative: tl.constexpr,
    compute_type: tl.constexpr,
    write_left_fp32: tl.constexpr,
    block_channels: tl.constexpr,
    block_reduction: tl.constexpr,
    program_start=None,
) -> None:
    row_id = paged_program_id(program_start)
    channel_block = feature_tile_id()
    rows_i_i64 = tl.cast(rows_i, tl.int64)
    rows_j_i64 = tl.cast(rows_j, tl.int64)
    max_tokens_i64 = tl.cast(max_tokens, tl.int64)
    channels_i64 = tl.cast(channels, tl.int64)

    batch = row_id // max_tokens_i64
    token_index = row_id - batch * max_tokens_i64
    in_batch = batch < batch_size

    c_offsets = channel_block * block_channels + tl.arange(0, block_channels).to(tl.int64)
    c_mask = c_offsets < channels_i64
    if col_contiguous:
        c_byte_offsets = c_offsets
    else:
        c_byte_offsets = c_offsets * stride_c

    batch_base = _strided_row_bases(
        batch,
        batch_rank_mode,
        batch_d1,
        batch_d2,
        batch_s0,
        batch_s1,
        batch_s2,
        batch_extra_shape,
        batch_extra_strides,
    )
    reduction_lanes = tl.arange(0, block_reduction).to(tl.int64)
    left_accumulator = tl.zeros((block_channels,), tl.float32)
    right_accumulator = tl.zeros((block_channels,), tl.float32)

    if square:
        valid_token = in_batch & (token_index < rows_i_i64)
        for reduction_start in range(0, rows_i_i64, block_reduction):
            k = reduction_start + reduction_lanes
            k_mask = valid_token & (k < rows_i_i64)
            load_mask = k_mask[:, None] & c_mask[None, :]
            left_ptrs = (
                upstream_ptr + batch_base + token_index * stride_i + k[:, None] * stride_j + c_byte_offsets[None, :]
            )
            right_ptrs = (
                upstream_ptr + batch_base + k[:, None] * stride_i + token_index * stride_j + c_byte_offsets[None, :]
            )
            left_vals = tl.load(left_ptrs, mask=load_mask, other=0.0)
            right_vals = tl.load(right_ptrs, mask=load_mask, other=0.0)
            if upstream_negative:
                left_vals = negate_float_bits(left_vals)
                right_vals = negate_float_bits(right_vals)
            if left_vals.dtype != compute_type:
                left_vals = left_vals.to(compute_type)
                right_vals = right_vals.to(compute_type)
            left_accumulator += tl.sum(left_vals.to(tl.float32), axis=0)
            right_accumulator += tl.sum(right_vals.to(tl.float32), axis=0)
    else:
        valid_left = in_batch & (token_index < rows_i_i64)
        for reduction_start in range(0, rows_j_i64, block_reduction):
            k = reduction_start + reduction_lanes
            load_mask = (valid_left & (k < rows_j_i64))[:, None] & c_mask[None, :]
            left_ptrs = (
                upstream_ptr + batch_base + token_index * stride_i + k[:, None] * stride_j + c_byte_offsets[None, :]
            )
            left_vals = tl.load(left_ptrs, mask=load_mask, other=0.0)
            if upstream_negative:
                left_vals = negate_float_bits(left_vals)
            if left_vals.dtype != compute_type:
                left_vals = left_vals.to(compute_type)
            left_accumulator += tl.sum(left_vals.to(tl.float32), axis=0)

        valid_right = in_batch & (token_index < rows_j_i64)
        for reduction_start in range(0, rows_i_i64, block_reduction):
            k = reduction_start + reduction_lanes
            load_mask = (valid_right & (k < rows_i_i64))[:, None] & c_mask[None, :]
            right_ptrs = (
                upstream_ptr + batch_base + k[:, None] * stride_i + token_index * stride_j + c_byte_offsets[None, :]
            )
            right_vals = tl.load(right_ptrs, mask=load_mask, other=0.0)
            if upstream_negative:
                right_vals = negate_float_bits(right_vals)
            if right_vals.dtype != compute_type:
                right_vals = right_vals.to(compute_type)
            right_accumulator += tl.sum(right_vals.to(tl.float32), axis=0)

    left_store_mask = in_batch & (token_index < rows_i_i64) & c_mask
    right_store_mask = in_batch & (token_index < rows_j_i64) & c_mask
    left_out_offsets = (batch * rows_i_i64 + token_index) * channels_i64 + c_offsets
    right_out_offsets = (batch * rows_j_i64 + token_index) * channels_i64 + c_offsets
    tl.store(grad_left_ptr + left_out_offsets, left_accumulator.to(compute_type), mask=left_store_mask)
    tl.store(grad_right_ptr + right_out_offsets, right_accumulator.to(compute_type), mask=right_store_mask)
    if write_left_fp32:
        tl.store(grad_left_fp32_ptr + left_out_offsets, left_accumulator, mask=left_store_mask)


@triton.jit
def _token_dual_projection_forward(
    token_ptr,
    weight_ptr,
    left_out_ptr,
    right_out_ptr,
    num_rows,
    token_size,
    packed_size,
    pair_prefix_size,
    channels,
    output_stride,
    block_rows: tl.constexpr,
    block_channels: tl.constexpr,
    block_reduction: tl.constexpr,
    input_precision: tl.constexpr,
    program_start=None,
) -> None:
    rows = paged_program_id(program_start) * block_rows + tl.arange(0, block_rows).to(tl.int64)
    channel_offsets = feature_tile_id() * block_channels + tl.arange(0, block_channels).to(tl.int64)
    row_mask = rows < num_rows
    channel_mask = channel_offsets < channels

    accumulator_left = tl.zeros((block_rows, block_channels), tl.float32)
    accumulator_right = tl.zeros((block_rows, block_channels), tl.float32)
    token_row = token_ptr + rows[:, None].to(tl.int64) * token_size
    weight_row = weight_ptr + channel_offsets[:, None].to(tl.int64) * packed_size + pair_prefix_size
    for reduction_start in range(0, token_size, block_reduction):
        reduction = reduction_start + tl.arange(0, block_reduction)
        reduction_mask = reduction < token_size
        load_mask = row_mask[:, None] & reduction_mask[None, :]
        token = tl.load(token_row + reduction[None, :], mask=load_mask, other=0.0)
        weight_mask = channel_mask[:, None] & reduction_mask[None, :]
        left_weight = tl.load(weight_row + reduction[None, :], mask=weight_mask, other=0.0)
        right_weight = tl.load(weight_row + token_size + reduction[None, :], mask=weight_mask, other=0.0)
        accumulator_left = _factorized_dot(token, tl.trans(left_weight), input_precision, False, accumulator_left)
        accumulator_right = _factorized_dot(token, tl.trans(right_weight), input_precision, False, accumulator_right)

    out_offsets = rows[:, None].to(tl.int64) * output_stride + channel_offsets[None, :]
    store_mask = row_mask[:, None] & channel_mask[None, :]
    tl.store(left_out_ptr + out_offsets, accumulator_left, mask=store_mask)
    tl.store(right_out_ptr + out_offsets, accumulator_right, mask=store_mask)


@triton.jit
def _segmented_factorized_linear_forward(
    pair_ptr,
    left_ptr,
    right_ptr,
    weight_ptr,
    bias_ptr,
    token_offsets_ptr,
    pair_offsets_ptr,
    out_ptr,
    num_samples,
    groups: tl.constexpr,
    pair_size,
    token_size,
    pair_prefix_size,
    channels,
    pair_weight_layout: tl.constexpr,
    has_bias: tl.constexpr,
    num_programs: tl.constexpr,
    block_rows: tl.constexpr,
    block_channels: tl.constexpr,
    block_reduction: tl.constexpr,
    input_precision: tl.constexpr,
) -> None:
    tile_index = tl.program_id(0).to(tl.int64)
    last_problem_end = tile_index * 0
    row_lanes = tl.arange(0, block_rows).to(tl.int64)
    channel_lanes = tl.arange(0, block_channels).to(tl.int64)
    channel_blocks = tl.cdiv(tl.cast(channels, tl.int64), block_channels)
    token_size_i64 = tl.cast(token_size, tl.int64)
    packed_size = tl.cast(pair_size, tl.int64) + 2 * token_size_i64

    for sample_index in range(0, num_samples):
        sample = sample_index
        token_start = tl.load(token_offsets_ptr + sample).to(tl.int64)
        token_end = tl.load(token_offsets_ptr + sample + 1).to(tl.int64)
        size = token_end - token_start
        cell_start = tl.load(pair_offsets_ptr + sample).to(tl.int64)
        cells = size * size * groups
        row_blocks = tl.cdiv(cells, block_rows)
        tiles = row_blocks * channel_blocks
        problem_end = last_problem_end + tiles

        while tile_index >= last_problem_end and tile_index < problem_end:
            local_tile = tile_index - last_problem_end
            channel_block = local_tile % channel_blocks
            row_block = local_tile // channel_blocks
            local_rows = row_block * block_rows + row_lanes
            row_mask = local_rows < cells
            rows = cell_start * groups + local_rows
            channels_offsets = channel_block * block_channels + channel_lanes
            channel_mask = channels_offsets < channels

            group = local_rows % groups
            local_cells = local_rows // groups
            row_i = local_cells // size
            row_j = local_cells - row_i * size
            accumulator = tl.zeros((block_rows, block_channels), tl.float32)
            pair_row = pair_ptr + rows[:, None] * pair_size
            pair_weight_row = weight_ptr + channels_offsets[:, None] * packed_size
            if pair_weight_layout == 2:
                pair_weight_row += 2 * token_size_i64
            for reduction_start in range(0, pair_size, block_reduction):
                reduction = reduction_start + tl.arange(0, block_reduction)
                reduction_i64 = reduction.to(tl.int64)
                reduction_mask = reduction < pair_size
                if pair_weight_layout != 1:
                    pair_weight_offsets = reduction_i64
                else:
                    pair_weight_offsets = tl.where(
                        reduction < pair_prefix_size,
                        reduction_i64,
                        reduction_i64 + 2 * token_size_i64,
                    )
                pair = tl.load(
                    pair_row + reduction_i64[None, :],
                    mask=row_mask[:, None] & reduction_mask[None, :],
                    other=0.0,
                )
                pair_weight = tl.load(
                    pair_weight_row + pair_weight_offsets[None, :],
                    mask=channel_mask[:, None] & reduction_mask[None, :],
                    other=0.0,
                )
                accumulator = _factorized_dot(pair, tl.trans(pair_weight), input_precision, False, accumulator)

            output_mask = row_mask[:, None] & channel_mask[None, :]
            left = tl.load(
                left_ptr + ((token_start + row_i) * groups + group)[:, None] * channels + channels_offsets[None, :],
                mask=output_mask,
                other=0.0,
            ).to(tl.float32)
            right = tl.load(
                right_ptr + ((token_start + row_j) * groups + group)[:, None] * channels + channels_offsets[None, :],
                mask=output_mask,
                other=0.0,
            ).to(tl.float32)
            accumulator += left + right
            if has_bias:
                bias = tl.load(bias_ptr + channels_offsets, mask=channel_mask, other=0.0).to(tl.float32)
                accumulator += bias[None, :]
            tl.store(
                out_ptr + rows[:, None] * channels + channels_offsets[None, :],
                accumulator,
                mask=output_mask,
            )
            tile_index += num_programs

        last_problem_end = problem_end


@triton.jit
def _segmented_factorized_linear_token_reduce(
    upstream_ptr,
    token_offsets_ptr,
    pair_offsets_ptr,
    grad_left_ptr,
    grad_right_ptr,
    grad_left_fp32_ptr,
    num_samples,
    channels,
    num_programs: tl.constexpr,
    block_rows: tl.constexpr,
    block_channels: tl.constexpr,
    block_reduction: tl.constexpr,
    upstream_negative: tl.constexpr,
    compute_type: tl.constexpr,
    write_left_fp32: tl.constexpr,
    upstream_cell_stride: tl.constexpr = None,
    upstream_feature_shape: tl.constexpr = (),
    upstream_feature_strides: tl.constexpr = (),
) -> None:
    tile_index = tl.program_id(0).to(tl.int64)
    last_problem_end = tile_index * 0
    channel_lanes = tl.arange(0, block_channels).to(tl.int64)
    reduction_lanes = tl.arange(0, block_reduction).to(tl.int64)
    channel_blocks = tl.cdiv(tl.cast(channels, tl.int64), block_channels)

    for sample_index in range(0, num_samples):
        sample = sample_index
        token_start = tl.load(token_offsets_ptr + sample).to(tl.int64)
        token_end = tl.load(token_offsets_ptr + sample + 1).to(tl.int64)
        size = token_end - token_start
        cell_start = tl.load(pair_offsets_ptr + sample).to(tl.int64)
        token_blocks = tl.cdiv(size, block_rows)
        tiles = token_blocks * channel_blocks
        problem_end = last_problem_end + tiles

        while tile_index >= last_problem_end and tile_index < problem_end:
            local_tile = tile_index - last_problem_end
            channel_block = local_tile % channel_blocks
            token_index = (local_tile // channel_blocks) * block_rows
            channel_offsets = channel_block * block_channels + channel_lanes
            channel_mask = channel_offsets < channels
            if upstream_cell_stride is None:
                cell_stride = channels
                feature_offsets = channel_offsets
            else:
                cell_stride = upstream_cell_stride
                feature_offsets = row_offset(channel_offsets, upstream_feature_shape, upstream_feature_strides)
            left_accumulator = tl.zeros((block_channels,), tl.float32)
            right_accumulator = tl.zeros((block_channels,), tl.float32)

            for reduction_start in range(0, size, block_reduction):
                reduction = reduction_start + reduction_lanes
                reduction_mask = reduction < size
                left_cells = cell_start + token_index * size + reduction
                right_cells = cell_start + reduction * size + token_index
                load_mask = reduction_mask[:, None] & channel_mask[None, :]
                left_values = tl.load(
                    upstream_ptr + left_cells[:, None] * cell_stride + feature_offsets[None, :],
                    mask=load_mask,
                    other=0.0,
                )
                right_values = tl.load(
                    upstream_ptr + right_cells[:, None] * cell_stride + feature_offsets[None, :],
                    mask=load_mask,
                    other=0.0,
                )
                if upstream_negative:
                    left_values = negate_float_bits(left_values)
                    right_values = negate_float_bits(right_values)
                if left_values.dtype != compute_type:
                    left_values = left_values.to(compute_type)
                    right_values = right_values.to(compute_type)
                left_accumulator += tl.sum(left_values.to(tl.float32), axis=0)
                right_accumulator += tl.sum(right_values.to(tl.float32), axis=0)

            output_offsets = (token_start + token_index) * channels + channel_offsets
            tl.store(grad_left_ptr + output_offsets, left_accumulator.to(compute_type), mask=channel_mask)
            tl.store(grad_right_ptr + output_offsets, right_accumulator.to(compute_type), mask=channel_mask)
            if write_left_fp32:
                tl.store(grad_left_fp32_ptr + output_offsets, left_accumulator, mask=channel_mask)
            tile_index += num_programs

        last_problem_end = problem_end


@triton.jit
def _factorized_grad_pair(
    upstream_ptr,
    weight_ptr,
    grad_pair_ptr,
    num_rows,
    channels,
    pair_size,
    token_size,
    pair_prefix_size,
    up_d1,
    up_d2,
    up_s0,
    up_s1,
    up_s2,
    up_col_stride,
    weight_row_stride,
    weight_col_stride,
    up_rank_mode: tl.constexpr,
    up_extra_shape: tl.constexpr,
    up_extra_strides: tl.constexpr,
    up_col_contiguous: tl.constexpr,
    upstream_negative: tl.constexpr,
    weight_negative: tl.constexpr,
    pair_weight_layout: tl.constexpr,
    compute_type: tl.constexpr,
    block_rows: tl.constexpr,
    block_channels: tl.constexpr,
    block_reduction: tl.constexpr,
    input_precision: tl.constexpr,
    fp16_accumulation: tl.constexpr,
    program_start=None,
) -> None:
    rows = paged_program_id(program_start) * block_rows + tl.arange(0, block_rows).to(tl.int64)
    pair_cols = feature_tile_id() * block_channels + tl.arange(0, block_channels).to(tl.int64)
    row_mask = rows < num_rows
    col_mask = pair_cols < pair_size

    up_bases = _strided_row_bases(
        rows, up_rank_mode, up_d1, up_d2, up_s0, up_s1, up_s2, up_extra_shape, up_extra_strides
    )
    weight_cols = _pair_weight_column_offsets(
        pair_cols,
        pair_prefix_size,
        tl.cast(token_size, tl.int64),
        pair_weight_layout,
    )
    acc_dtype: tl.constexpr = tl.float16 if fp16_accumulation else tl.float32
    accumulator = tl.zeros((block_rows, block_channels), acc_dtype)

    for reduction_start in range(0, channels, block_reduction):
        c_offs = reduction_start + tl.arange(0, block_reduction).to(tl.int64)
        c_mask = c_offs < channels
        up_tile = _load_strided_tile(
            upstream_ptr,
            up_bases,
            row_mask,
            c_offs,
            c_mask,
            up_col_stride,
            up_col_contiguous,
            upstream_negative,
            compute_type,
        )
        w_tile = tl.load(
            weight_ptr + c_offs[:, None] * weight_row_stride + weight_cols[None, :] * weight_col_stride,
            mask=c_mask[:, None] & col_mask[None, :],
            other=0.0,
        )
        if weight_negative:
            w_tile = negate_float_bits(w_tile)
        if w_tile.dtype != compute_type:
            w_tile = w_tile.to(compute_type)
        accumulator = _factorized_dot(up_tile, w_tile, input_precision, fp16_accumulation, accumulator)

    result = accumulator.to(compute_type)
    tl.store(
        grad_pair_ptr + rows[:, None] * pair_size + pair_cols[None, :],
        result,
        mask=row_mask[:, None] & col_mask[None, :],
    )


@triton.jit
def _factorized_grad_token(
    grad_left_ptr,
    grad_right_ptr,
    weight_ptr,
    grad_token_ptr,
    num_rows,
    channels,
    token_size,
    pair_prefix_size,
    weight_row_stride,
    weight_col_stride,
    weight_negative: tl.constexpr,
    reverse_tokens: tl.constexpr,
    compute_type: tl.constexpr,
    block_rows: tl.constexpr,
    block_channels: tl.constexpr,
    block_reduction: tl.constexpr,
    input_precision: tl.constexpr,
    fp16_accumulation: tl.constexpr,
    program_start=None,
) -> None:
    rows = paged_program_id(program_start) * block_rows + tl.arange(0, block_rows).to(tl.int64)
    token_cols = feature_tile_id() * block_channels + tl.arange(0, block_channels).to(tl.int64)
    row_mask = rows < num_rows
    col_mask = token_cols < token_size

    prefix_i64 = tl.cast(pair_prefix_size, tl.int64)
    token_i64 = tl.cast(token_size, tl.int64)
    if reverse_tokens:
        left_col_base = prefix_i64 + token_i64
        right_col_base = prefix_i64
    else:
        left_col_base = prefix_i64
        right_col_base = prefix_i64 + token_i64

    acc_dtype: tl.constexpr = tl.float16 if fp16_accumulation else tl.float32
    accumulator = tl.zeros((block_rows, block_channels), acc_dtype)
    left_row_ptr = grad_left_ptr + rows[:, None] * channels
    right_row_ptr = grad_right_ptr + rows[:, None] * channels

    for reduction_start in range(0, channels, block_reduction):
        c_offs = reduction_start + tl.arange(0, block_reduction).to(tl.int64)
        c_mask = c_offs < channels
        act_mask = row_mask[:, None] & c_mask[None, :]
        w_mask = c_mask[:, None] & col_mask[None, :]

        gl = tl.load(left_row_ptr + c_offs[None, :], mask=act_mask, other=0.0).to(compute_type)
        gr = tl.load(right_row_ptr + c_offs[None, :], mask=act_mask, other=0.0).to(compute_type)
        wl = tl.load(
            weight_ptr
            + c_offs[:, None] * weight_row_stride
            + (left_col_base + token_cols[None, :]) * weight_col_stride,
            mask=w_mask,
            other=0.0,
        )
        wr = tl.load(
            weight_ptr
            + c_offs[:, None] * weight_row_stride
            + (right_col_base + token_cols[None, :]) * weight_col_stride,
            mask=w_mask,
            other=0.0,
        )
        if weight_negative:
            wl = negate_float_bits(wl)
            wr = negate_float_bits(wr)
        if wl.dtype != compute_type:
            wl = wl.to(compute_type)
            wr = wr.to(compute_type)
        accumulator = _factorized_dot(gl, wl, input_precision, fp16_accumulation, accumulator)
        accumulator = _factorized_dot(gr, wr, input_precision, fp16_accumulation, accumulator)

    tl.store(
        grad_token_ptr + rows[:, None] * token_size + token_cols[None, :],
        accumulator.to(compute_type),
        mask=row_mask[:, None] & col_mask[None, :],
    )


@triton.jit
def _factorized_weight_backward_partials(
    upstream_ptr,
    pair_ptr,
    token_ptr,
    grad_left_ptr,
    grad_right_ptr,
    partials_ptr,
    pair_rows,
    token_rows,
    channels,
    pair_size,
    token_size,
    pair_prefix_size,
    pair_col_blocks,
    token_col_blocks,
    num_splits,
    num_token_splits,
    up_d1,
    up_d2,
    up_s0,
    up_s1,
    up_s2,
    up_col_stride,
    pair_d1,
    pair_d2,
    pair_s0,
    pair_s1,
    pair_s2,
    pair_col_stride,
    tok_d1,
    tok_d2,
    tok_s0,
    tok_s1,
    tok_s2,
    tok_col_stride,
    up_rank_mode: tl.constexpr,
    up_extra_shape: tl.constexpr,
    up_extra_strides: tl.constexpr,
    up_col_contiguous: tl.constexpr,
    pair_rank_mode: tl.constexpr,
    pair_extra_shape: tl.constexpr,
    pair_extra_strides: tl.constexpr,
    pair_col_contiguous: tl.constexpr,
    tok_rank_mode: tl.constexpr,
    tok_extra_shape: tl.constexpr,
    tok_extra_strides: tl.constexpr,
    tok_col_contiguous: tl.constexpr,
    upstream_negative: tl.constexpr,
    pair_negative: tl.constexpr,
    token_negative: tl.constexpr,
    pair_weight_layout: tl.constexpr,
    reverse_tokens: tl.constexpr,
    has_pair: tl.constexpr,
    has_token: tl.constexpr,
    compute_type: tl.constexpr,
    block_channels: tl.constexpr,
    block_inputs: tl.constexpr,
    block_reduction: tl.constexpr,
    input_precision: tl.constexpr,
    fp16_accumulation: tl.constexpr,
    program_start=None,
) -> None:
    split = paged_program_id(program_start)
    tile = feature_tile_id()
    pair_tiles = tl.cdiv(tl.cast(channels, tl.int64), block_channels) * pair_col_blocks
    packed_width = tl.cast(pair_size, tl.int64) + 2 * tl.cast(token_size, tl.int64)
    split_base = split * tl.cast(channels, tl.int64) * packed_width
    acc_dtype: tl.constexpr = tl.float16 if fp16_accumulation else tl.float32

    if has_pair:
        if tile < pair_tiles:
            c_block = tile // pair_col_blocks
            p_block = tile - c_block * pair_col_blocks
            c_offs = c_block * block_channels + tl.arange(0, block_channels).to(tl.int64)
            p_offs = p_block * block_inputs + tl.arange(0, block_inputs).to(tl.int64)
            c_mask = c_offs < channels
            p_mask = p_offs < pair_size

            acc = tl.zeros((block_channels, block_inputs), acc_dtype)
            row_start = split * block_reduction
            row_lanes = tl.arange(0, block_reduction).to(tl.int64)
            while row_start < pair_rows:
                rows = row_start + row_lanes
                r_mask = rows < pair_rows
                up_bases = _strided_row_bases(
                    rows, up_rank_mode, up_d1, up_d2, up_s0, up_s1, up_s2, up_extra_shape, up_extra_strides
                )
                pair_bases = _strided_row_bases(
                    rows,
                    pair_rank_mode,
                    pair_d1,
                    pair_d2,
                    pair_s0,
                    pair_s1,
                    pair_s2,
                    pair_extra_shape,
                    pair_extra_strides,
                )
                up_tile = _load_strided_tile(
                    upstream_ptr,
                    up_bases,
                    r_mask,
                    c_offs,
                    c_mask,
                    up_col_stride,
                    up_col_contiguous,
                    upstream_negative,
                    compute_type,
                )
                pair_tile = _load_strided_tile(
                    pair_ptr,
                    pair_bases,
                    r_mask,
                    p_offs,
                    p_mask,
                    pair_col_stride,
                    pair_col_contiguous,
                    pair_negative,
                    compute_type,
                )
                acc = _factorized_dot(tl.trans(up_tile), pair_tile, input_precision, fp16_accumulation, acc)
                row_start += num_splits * block_reduction

            w_cols = _pair_weight_column_offsets(
                p_offs,
                pair_prefix_size,
                tl.cast(token_size, tl.int64),
                pair_weight_layout,
            )
            tl.store(
                partials_ptr + split_base + c_offs[:, None] * packed_width + w_cols[None, :],
                acc.to(tl.float32),
                mask=c_mask[:, None] & p_mask[None, :],
            )
            return

    if has_token:
        tok_tile = tile - pair_tiles
        if tok_tile >= tl.cdiv(tl.cast(channels, tl.int64), block_channels) * token_col_blocks:
            return
        if split >= num_token_splits:
            return
        c_block = tok_tile // token_col_blocks
        t_block = tok_tile - c_block * token_col_blocks
        c_offs = c_block * block_channels + tl.arange(0, block_channels).to(tl.int64)
        t_offs = t_block * block_inputs + tl.arange(0, block_inputs).to(tl.int64)
        c_mask = c_offs < channels
        t_mask = t_offs < token_size

        acc_left = tl.zeros((block_channels, block_inputs), acc_dtype)
        acc_right = tl.zeros((block_channels, block_inputs), acc_dtype)
        row_start = split * block_reduction
        row_lanes = tl.arange(0, block_reduction).to(tl.int64)
        while row_start < token_rows:
            rows = row_start + row_lanes
            r_mask = rows < token_rows
            tok_bases = _strided_row_bases(
                rows, tok_rank_mode, tok_d1, tok_d2, tok_s0, tok_s1, tok_s2, tok_extra_shape, tok_extra_strides
            )
            tok_vals = _load_strided_tile(
                token_ptr,
                tok_bases,
                r_mask,
                t_offs,
                t_mask,
                tok_col_stride,
                tok_col_contiguous,
                token_negative,
                compute_type,
            )
            gl_mask = r_mask[:, None] & c_mask[None, :]
            gl = tl.load(grad_left_ptr + rows[:, None] * channels + c_offs[None, :], mask=gl_mask, other=0.0).to(
                compute_type
            )
            gr = tl.load(grad_right_ptr + rows[:, None] * channels + c_offs[None, :], mask=gl_mask, other=0.0).to(
                compute_type
            )
            acc_left = _factorized_dot(tl.trans(gl), tok_vals, input_precision, fp16_accumulation, acc_left)
            acc_right = _factorized_dot(tl.trans(gr), tok_vals, input_precision, fp16_accumulation, acc_right)
            row_start += num_token_splits * block_reduction

        prefix_i64 = tl.cast(pair_prefix_size, tl.int64)
        token_i64 = tl.cast(token_size, tl.int64)
        if reverse_tokens:
            left_col_base = prefix_i64 + token_i64
            right_col_base = prefix_i64
        else:
            left_col_base = prefix_i64
            right_col_base = prefix_i64 + token_i64

        store_mask = c_mask[:, None] & t_mask[None, :]
        tl.store(
            partials_ptr + split_base + c_offs[:, None] * packed_width + (left_col_base + t_offs[None, :]),
            acc_left.to(tl.float32),
            mask=store_mask,
        )
        tl.store(
            partials_ptr + split_base + c_offs[:, None] * packed_width + (right_col_base + t_offs[None, :]),
            acc_right.to(tl.float32),
            mask=store_mask,
        )


@triton.jit
def _column_sum_partials(
    source_ptr,
    partials_ptr,
    num_rows,
    channels,
    num_splits,
    d1,
    d2,
    s0,
    s1,
    s2,
    col_stride,
    rank_mode: tl.constexpr,
    extra_shape: tl.constexpr,
    extra_strides: tl.constexpr,
    col_contiguous: tl.constexpr,
    source_negative: tl.constexpr,
    compute_type: tl.constexpr,
    block_rows: tl.constexpr,
    block_channels: tl.constexpr,
    program_start=None,
) -> None:
    split = paged_program_id(program_start)
    c_offs = feature_tile_id() * block_channels + tl.arange(0, block_channels).to(tl.int64)
    c_mask = c_offs < channels

    acc = tl.zeros((block_channels,), tl.float32)
    row_start = split * block_rows
    row_lanes = tl.arange(0, block_rows).to(tl.int64)
    while row_start < num_rows:
        rows = row_start + row_lanes
        r_mask = rows < num_rows
        bases = _strided_row_bases(rows, rank_mode, d1, d2, s0, s1, s2, extra_shape, extra_strides)
        vals = _load_strided_tile(
            source_ptr,
            bases,
            r_mask,
            c_offs,
            c_mask,
            col_stride,
            col_contiguous,
            source_negative,
            compute_type,
        )
        acc += tl.sum(vals.to(tl.float32), axis=0)
        row_start += num_splits * block_rows

    tl.store(partials_ptr + split * channels + c_offs, acc, mask=c_mask)


@triton.jit
def _partial_sum_reduce(
    partials_ptr,
    out_ptr,
    num_splits,
    num_token_splits,
    total_elements,
    packed_width,
    pair_prefix_size,
    token_size,
    has_separate_token_splits: tl.constexpr,
    compute_type: tl.constexpr,
    fp16_accumulation: tl.constexpr,
    block_columns: tl.constexpr,
    block_splits: tl.constexpr,
    program_start=None,
) -> None:
    columns = paged_program_id(program_start) * block_columns + tl.arange(0, block_columns).to(tl.int64)
    col_mask = columns < total_elements

    if has_separate_token_splits:
        col_in_row = columns % packed_width
        is_token_col = (col_in_row >= pair_prefix_size) & (col_in_row < pair_prefix_size + 2 * token_size)
        col_split_limit = tl.where(is_token_col, num_token_splits, num_splits)
    else:
        col_split_limit = tl.full((block_columns,), num_splits, tl.int64)

    acc_dtype: tl.constexpr = tl.float16 if fp16_accumulation else tl.float32
    if block_splits == 1:
        reduced = tl.zeros((block_columns,), acc_dtype)
        for row in range(0, num_splits):
            vals = tl.load(
                partials_ptr + row * total_elements + columns,
                mask=col_mask & (row < col_split_limit),
                other=0.0,
            ).to(acc_dtype)
            reduced += vals
    else:
        split_lanes = tl.arange(0, block_splits).to(tl.int64)
        accumulator = tl.zeros((block_splits, block_columns), acc_dtype)
        for start in range(0, num_splits, block_splits):
            rows = start + split_lanes
            vals = tl.load(
                partials_ptr + rows[:, None] * total_elements + columns[None, :],
                mask=(rows[:, None] < col_split_limit[None, :]) & col_mask[None, :],
                other=0.0,
            ).to(acc_dtype)
            accumulator += vals
        reduced = tl.sum(accumulator, axis=0)

    rounded = reduced.to(compute_type)
    tl.store(out_ptr + columns, rounded, mask=col_mask)


@triton.jit
def _factorized_fp32_mm(
    left_ptr,
    right_ptr,
    out_ptr,
    num_rows,
    num_cols,
    reduction_size,
    left_row_stride,
    left_col_stride,
    right_row_stride,
    right_col_stride,
    left_negative: tl.constexpr,
    right_negative: tl.constexpr,
    promote_to_fp32: tl.constexpr,
    block_rows: tl.constexpr,
    block_cols: tl.constexpr,
    block_reduction: tl.constexpr,
    input_precision: tl.constexpr,
    program_start=None,
) -> None:
    rows = paged_program_id(program_start) * block_rows + tl.arange(0, block_rows).to(tl.int64)
    cols = feature_tile_id() * block_cols + tl.arange(0, block_cols).to(tl.int64)
    r_mask = rows < num_rows
    c_mask = cols < num_cols

    accumulator = tl.zeros((block_rows, block_cols), tl.float32)
    for start in range(0, reduction_size, block_reduction):
        k = start + tl.arange(0, block_reduction).to(tl.int64)
        k_mask = k < reduction_size
        lhs = tl.load(
            left_ptr + rows[:, None] * left_row_stride + k[None, :] * left_col_stride,
            mask=r_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        rhs = tl.load(
            right_ptr + k[:, None] * right_row_stride + cols[None, :] * right_col_stride,
            mask=k_mask[:, None] & c_mask[None, :],
            other=0.0,
        )
        if left_negative:
            lhs = negate_float_bits(lhs)
        if right_negative:
            rhs = negate_float_bits(rhs)
        if promote_to_fp32:
            lhs = lhs.to(tl.float32)
            rhs = rhs.to(tl.float32)
        accumulator = _factorized_dot(lhs, rhs, input_precision, False, accumulator)

    tl.store(
        out_ptr + rows[:, None] * num_cols + cols[None, :],
        accumulator,
        mask=r_mask[:, None] & c_mask[None, :],
    )


@triton.jit
def _segmented_token_tangent_add(
    tangent_ptr,
    left_tangent_ptr,
    right_tangent_ptr,
    token_offsets_ptr,
    pair_offsets_ptr,
    out_ptr,
    num_samples,
    num_groups,
    channels,
    num_programs: tl.constexpr,
    block_rows: tl.constexpr,
    block_channels: tl.constexpr,
) -> None:
    tile_index = tl.program_id(0).to(tl.int64)
    last_end = tile_index * 0
    groups_i64 = tl.cast(num_groups, tl.int64)
    channels_i64 = tl.cast(channels, tl.int64)
    channel_blocks = tl.cdiv(channels_i64, block_channels)

    for sample in range(0, num_samples):
        token_start = tl.load(token_offsets_ptr + sample).to(tl.int64)
        token_end = tl.load(token_offsets_ptr + sample + 1).to(tl.int64)
        pair_start = tl.load(pair_offsets_ptr + sample).to(tl.int64)
        tokens = token_end - token_start
        sample_rows = tokens * tokens * groups_i64
        row_blocks = tl.cdiv(sample_rows, block_rows)
        tiles_per_sample = row_blocks * channel_blocks
        problem_end = last_end + tiles_per_sample

        while tile_index >= last_end and tile_index < problem_end:
            local_tile = tile_index - last_end
            row_block = local_tile // channel_blocks
            col_block = local_tile - row_block * channel_blocks
            local_rows = row_block * block_rows + tl.arange(0, block_rows).to(tl.int64)
            cols = col_block * block_channels + tl.arange(0, block_channels).to(tl.int64)
            r_mask = local_rows < sample_rows
            c_mask = cols < channels_i64
            mask = r_mask[:, None] & c_mask[None, :]

            cell = local_rows // groups_i64
            group = local_rows - cell * groups_i64
            row_i = cell // tokens
            col_j = cell - row_i * tokens

            pair_flat = (pair_start + cell) * groups_i64 + group
            left_flat = (token_start + row_i) * groups_i64 + group
            right_flat = (token_start + col_j) * groups_i64 + group

            base = tl.load(tangent_ptr + pair_flat[:, None] * channels_i64 + cols[None, :], mask=mask, other=0.0)
            lhs = tl.load(left_tangent_ptr + left_flat[:, None] * channels_i64 + cols[None, :], mask=mask, other=0.0)
            rhs = tl.load(right_tangent_ptr + right_flat[:, None] * channels_i64 + cols[None, :], mask=mask, other=0.0)
            tl.store(out_ptr + pair_flat[:, None] * channels_i64 + cols[None, :], base + lhs + rhs, mask=mask)
            tile_index += num_programs

        last_end = problem_end
