# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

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
def _row_and_channel_tile(program_start):
    # Iterate the channel tiles of one input block together, including padded
    # feature-grid planes. Each launch page spans the same set of row blocks.
    row_programs = tl.num_programs(0).to(tl.int64)
    channel_programs = tl.num_programs(1).to(tl.int64) * tl.num_programs(2)
    linear = feature_tile_id() * row_programs + tl.program_id(0)
    row = linear // channel_programs
    channel = linear - row * channel_programs
    if program_start is not None:
        row += tl.cast(program_start, tl.int64)
    return row, channel


@triton.jit
def _factorized_linear_tile(
    pair_ptr,
    left_ptr,
    right_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    pair_start,
    token_start,
    tokens,
    groups: tl.constexpr,
    in_batch,
    tile,
    tiles_j,
    channel_block,
    pair_size,
    token_size,
    pair_prefix_size,
    channels,
    token_projection_stride,
    pair_weight_layout: tl.constexpr,
    has_bias: tl.constexpr,
    block_i: tl.constexpr,
    block_j: tl.constexpr,
    block_channels: tl.constexpr,
    block_reduction: tl.constexpr,
    input_precision: tl.constexpr,
    pair_negative: tl.constexpr,
) -> None:
    block_rows: tl.constexpr = block_i * block_j
    tile_i = tile // tiles_j
    tile_j = tile - tile_i * tiles_j
    i_offsets = tile_i * block_i + tl.arange(0, block_i).to(tl.int64)
    j_offsets = tile_j * block_j + tl.arange(0, block_j).to(tl.int64)
    i_mask = in_batch & (i_offsets < tokens)
    j_mask = in_batch & (j_offsets < tokens)

    lanes = tl.arange(0, block_rows).to(tl.int64)
    row_i = tile_i * block_i + (lanes // block_j)
    row_j = tile_j * block_j + (lanes % block_j)
    row_mask = in_batch & (row_i < tokens) & (row_j < tokens)
    rows = pair_start + (row_i * tokens + row_j) * groups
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
        left_ptr + (token_start + i_offsets * groups)[:, None] * token_projection_stride + channel_offsets[None, :],
        mask=i_mask[:, None] & channel_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    right = tl.load(
        right_ptr + (token_start + j_offsets * groups)[:, None] * token_projection_stride + channel_offsets[None, :],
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
def _factorized_linear_forward(
    pair_ptr,
    left_ptr,
    right_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    batch_size,
    tokens,
    aligned_pair_size,
    pair_tail: tl.constexpr,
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
    pair_size = aligned_pair_size + pair_tail
    tile_id, channel_block = _row_and_channel_tile(program_start)
    tokens_i64 = tl.cast(tokens, tl.int64)
    tiles_i = tl.cdiv(tokens_i64, block_i)
    tiles_j = tl.cdiv(tokens_i64, block_j)
    tiles_per_batch = tiles_i * tiles_j
    batch = tile_id // tiles_per_batch
    token_start = batch * tokens_i64
    _factorized_linear_tile(
        pair_ptr,
        left_ptr,
        right_ptr,
        weight_ptr,
        bias_ptr,
        out_ptr,
        token_start * tokens_i64,
        token_start,
        tokens_i64,
        1,
        batch < batch_size,
        tile_id - batch * tiles_per_batch,
        tiles_j,
        channel_block,
        pair_size,
        token_size,
        pair_prefix_size,
        channels,
        token_projection_stride,
        pair_weight_layout,
        has_bias,
        block_i,
        block_j,
        block_channels,
        block_reduction,
        input_precision,
        pair_negative,
    )


@triton.jit
def _square_token_sums(
    upstream_ptr,
    batch_base,
    token_index,
    tokens,
    stride_i,
    stride_j,
    c_byte_offsets,
    c_mask,
    valid_token,
    upstream_negative: tl.constexpr,
    compute_type: tl.constexpr,
    block_channels: tl.constexpr,
    block_reduction: tl.constexpr,
):
    reduction_lanes = tl.arange(0, block_reduction).to(tl.int64)
    left_accumulator = tl.zeros((block_channels,), tl.float32)
    right_accumulator = tl.zeros((block_channels,), tl.float32)

    for reduction_start in range(0, tokens, block_reduction):
        k = reduction_start + reduction_lanes
        k_mask = valid_token & (k < tokens)
        load_mask = k_mask[:, None] & c_mask[None, :]
        left_ptrs = upstream_ptr + batch_base + token_index * stride_i + k[:, None] * stride_j + c_byte_offsets[None, :]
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
    return left_accumulator, right_accumulator


@triton.jit
def _factorized_grad_token_reduce(
    upstream_ptr,
    grad_left_ptr,
    grad_right_ptr,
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
    if square:
        left_accumulator, right_accumulator = _square_token_sums(
            upstream_ptr,
            batch_base,
            token_index,
            rows_i_i64,
            stride_i,
            stride_j,
            c_byte_offsets,
            c_mask,
            in_batch & (token_index < rows_i_i64),
            upstream_negative,
            compute_type,
            block_channels,
            block_reduction,
        )
    else:
        reduction_lanes = tl.arange(0, block_reduction).to(tl.int64)
        left_accumulator = tl.zeros((block_channels,), tl.float32)
        right_accumulator = tl.zeros((block_channels,), tl.float32)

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
    tl.store(grad_left_ptr + left_out_offsets, left_accumulator, mask=left_store_mask)
    tl.store(grad_right_ptr + right_out_offsets, right_accumulator, mask=right_store_mask)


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
    aligned_pair_size,
    pair_tail: tl.constexpr,
    token_size,
    pair_prefix_size,
    channels,
    pair_weight_layout: tl.constexpr,
    has_bias: tl.constexpr,
    num_programs: tl.constexpr,
    block_i: tl.constexpr,
    block_j: tl.constexpr,
    block_channels: tl.constexpr,
    block_reduction: tl.constexpr,
    input_precision: tl.constexpr,
) -> None:
    pair_size = aligned_pair_size + pair_tail
    tile_index = tl.program_id(0).to(tl.int64)
    last_problem_end = tile_index * 0
    channel_blocks = tl.cdiv(tl.cast(channels, tl.int64), block_channels)

    for sample in range(0, num_samples):
        token_start = tl.load(token_offsets_ptr + sample).to(tl.int64)
        token_end = tl.load(token_offsets_ptr + sample + 1).to(tl.int64)
        size = token_end - token_start
        cell_start = tl.load(pair_offsets_ptr + sample).to(tl.int64)
        tiles_j = tl.cdiv(size, block_j)
        tiles = tl.cdiv(size, block_i) * tiles_j * groups * channel_blocks
        problem_end = last_problem_end + tiles

        while tile_index >= last_problem_end and tile_index < problem_end:
            local_tile = tile_index - last_problem_end
            group_tile = local_tile // channel_blocks
            group = group_tile % groups
            _factorized_linear_tile(
                pair_ptr,
                left_ptr,
                right_ptr,
                weight_ptr,
                bias_ptr,
                out_ptr,
                cell_start * groups + group,
                token_start * groups + group,
                size,
                groups,
                True,
                group_tile // groups,
                tiles_j,
                local_tile - group_tile * channel_blocks,
                pair_size,
                token_size,
                pair_prefix_size,
                channels,
                channels,
                pair_weight_layout,
                has_bias,
                block_i,
                block_j,
                block_channels,
                block_reduction,
                input_precision,
                pair_negative=False,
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
    num_samples,
    channels,
    total_tokens,
    block_channels: tl.constexpr,
    block_reduction: tl.constexpr,
    upstream_negative: tl.constexpr,
    compute_type: tl.constexpr,
    upstream_cell_stride: tl.constexpr = None,
    upstream_feature_shape: tl.constexpr = (),
    upstream_feature_strides: tl.constexpr = (),
    program_start=None,
) -> None:
    # Adjacent programs reduce adjacent tokens within the same channel block.
    tile = paged_program_id(program_start)
    channel_block = tile // total_tokens
    token = tile - channel_block * total_tokens
    # Upper bound on token offsets skips repeated boundaries from empty samples.
    lo = tl.full((), 0, tl.int64)
    hi = tl.cast(num_samples, tl.int64)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        start = tl.load(token_offsets_ptr + mid).to(tl.int64)
        lo = tl.where(start <= token, mid, lo)
        hi = tl.where(start <= token, hi, mid)
    token_start = tl.load(token_offsets_ptr + lo).to(tl.int64)
    size = tl.load(token_offsets_ptr + hi).to(tl.int64) - token_start
    cell_start = tl.load(pair_offsets_ptr + lo).to(tl.int64)
    token_index = token - token_start
    channel_lanes = tl.arange(0, block_channels).to(tl.int64)
    channel_offsets = channel_block * block_channels + channel_lanes
    channel_mask = channel_offsets < channels
    if upstream_cell_stride is None:
        cell_stride = channels
        feature_offsets = channel_offsets
    else:
        cell_stride = upstream_cell_stride
        feature_offsets = row_offset(channel_offsets, upstream_feature_shape, upstream_feature_strides)
    left_accumulator, right_accumulator = _square_token_sums(
        upstream_ptr,
        cell_start * cell_stride,
        token_index,
        size,
        size * cell_stride,
        cell_stride,
        feature_offsets,
        channel_mask,
        True,
        upstream_negative,
        compute_type,
        block_channels,
        block_reduction,
    )
    output_offsets = token * channels + channel_offsets
    tl.store(grad_left_ptr + output_offsets, left_accumulator, mask=channel_mask)
    tl.store(grad_right_ptr + output_offsets, right_accumulator, mask=channel_mask)


@triton.jit
def _factorized_grad_pair(
    upstream_ptr,
    weight_ptr,
    grad_pair_ptr,
    num_rows,
    channels,
    aligned_pair_size,
    pair_tail: tl.constexpr,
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
    use_tma: tl.constexpr,
    program_start=None,
) -> None:
    pair_size = aligned_pair_size + pair_tail
    row_id, channel_block = _row_and_channel_tile(program_start)
    rows = row_id * block_rows + tl.arange(0, block_rows).to(tl.int64)
    pair_cols = channel_block * block_channels + tl.arange(0, block_channels).to(tl.int64)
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
        if use_tma:
            k = tl.cast(reduction_start, tl.int32)
            column = (channel_block * block_channels).to(tl.int32)
            weight_column = column + tl.where(column >= pair_prefix_size, 2 * token_size, 0)
            up_tile = upstream_ptr.load([(row_id * block_rows).to(tl.int32), k]).to(compute_type)
            w_tile = weight_ptr.load([k, weight_column.to(tl.int32)]).to(compute_type)
        else:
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
    other_ptr,
    features_ptr,
    partials_ptr,
    rows,
    channels,
    inputs,
    tiles,
    input_blocks,
    num_splits,
    split_column,
    gap,
    up_d1,
    up_d2,
    up_s0,
    up_s1,
    up_s2,
    up_col_stride,
    x_d1,
    x_d2,
    x_s0,
    x_s1,
    x_s2,
    x_col_stride,
    up_rank_mode: tl.constexpr,
    up_extra_shape: tl.constexpr,
    up_extra_strides: tl.constexpr,
    up_col_contiguous: tl.constexpr,
    x_rank_mode: tl.constexpr,
    x_extra_shape: tl.constexpr,
    x_extra_strides: tl.constexpr,
    x_col_contiguous: tl.constexpr,
    upstream_negative: tl.constexpr,
    features_negative: tl.constexpr,
    directions: tl.constexpr,
    direct: tl.constexpr,
    compute_type: tl.constexpr,
    block_channels: tl.constexpr,
    block_inputs: tl.constexpr,
    block_reduction: tl.constexpr,
    input_precision: tl.constexpr,
    fp16_accumulation: tl.constexpr,
    use_tma: tl.constexpr,
    program_start=None,
) -> None:
    program = paged_program_id(program_start)
    group = program // tiles
    tile = program - group * tiles
    split = group // directions
    side = group % directions
    if directions == 2:
        if side == 1:
            upstream_ptr = other_ptr

    c_block = tile // input_blocks
    x_block = tile - c_block * input_blocks
    c_offs = c_block * block_channels + tl.arange(0, block_channels).to(tl.int64)
    x_offs = x_block * block_inputs + tl.arange(0, block_inputs).to(tl.int64)
    c_mask = c_offs < channels
    x_mask = x_offs < inputs
    acc_dtype: tl.constexpr = tl.float16 if fp16_accumulation else tl.float32
    # Token broadcasts contribute partial sums to dWeight. Keep these in the
    # accumulator dtype and round the completed gradient only once.
    dot_dtype: tl.constexpr = acc_dtype if directions == 2 else compute_type
    acc = tl.zeros((block_channels, block_inputs), acc_dtype)
    lanes = tl.arange(0, block_reduction).to(tl.int64)
    for start in range(split * block_reduction, rows, num_splits * block_reduction):
        if use_tma:
            row = tl.cast(start, tl.int32)
            up = upstream_ptr.load([row, (c_block * block_channels).to(tl.int32)]).to(dot_dtype)
            features = features_ptr.load([row, (x_block * block_inputs).to(tl.int32)]).to(compute_type)
        else:
            r = start + lanes
            mask = r < rows
            up_bases = _strided_row_bases(
                r, up_rank_mode, up_d1, up_d2, up_s0, up_s1, up_s2, up_extra_shape, up_extra_strides
            )
            x_bases = _strided_row_bases(r, x_rank_mode, x_d1, x_d2, x_s0, x_s1, x_s2, x_extra_shape, x_extra_strides)
            up = _load_strided_tile(
                upstream_ptr,
                up_bases,
                mask,
                c_offs,
                c_mask,
                up_col_stride,
                up_col_contiguous,
                upstream_negative,
                dot_dtype,
            )
            features = _load_strided_tile(
                features_ptr,
                x_bases,
                mask,
                x_offs,
                x_mask,
                x_col_stride,
                x_col_contiguous,
                features_negative,
                compute_type,
            )
        acc = _factorized_dot(tl.trans(up), features.to(dot_dtype), input_precision, fp16_accumulation, acc)

    width = directions * tl.cast(inputs, tl.int64)
    columns = side * inputs + x_offs
    if direct:
        width += gap
        columns += tl.where(columns >= split_column, gap, 0)
        result = acc.to(compute_type)
    else:
        result = acc.to(tl.float32)
    row_bases = (split * channels + c_offs) * width
    tl.store(
        partials_ptr + row_bases[:, None] + columns[None, :],
        result,
        mask=c_mask[:, None] & x_mask[None, :],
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
    total_elements,
    width,
    split_column,
    gap,
    packed_output: tl.constexpr,
    compute_type: tl.constexpr,
    fp16_accumulation: tl.constexpr,
    block_columns: tl.constexpr,
    block_splits: tl.constexpr,
    program_start=None,
) -> None:
    columns = paged_program_id(program_start) * block_columns + tl.arange(0, block_columns).to(tl.int64)
    col_mask = columns < total_elements

    acc_dtype: tl.constexpr = tl.float16 if fp16_accumulation else tl.float32
    if block_splits == 1:
        reduced = tl.zeros((block_columns,), acc_dtype)
        for row in range(0, num_splits):
            vals = tl.load(
                partials_ptr + row * total_elements + columns,
                mask=col_mask,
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
                mask=(rows[:, None] < num_splits) & col_mask[None, :],
                other=0.0,
            ).to(acc_dtype)
            accumulator += vals
        reduced = tl.sum(accumulator, axis=0)

    rounded = reduced.to(compute_type)
    if packed_output:
        row = columns // width
        column = columns - row * width
        columns += row * gap + tl.where(column >= split_column, gap, 0)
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
