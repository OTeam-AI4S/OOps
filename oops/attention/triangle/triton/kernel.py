# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import triton
import triton.language as tl

from oops.core.triton import tile_loop_bound

from ...flash.triton.kernel import (
    MASKED_LOGIT,
    attention_probabilities,
    attention_probability_dot,
    attention_score_dot,
    attention_score_gradient,
    attention_value_update,
    attention_value_weights,
    normalize_attention_output,
    pack_softmax_statistics,
    unpack_softmax_statistics,
)

SAMPLE_TABLE_WIDTH = 8
# A full copy tile keeps each 32-key bias load aligned to whole memory sectors.
PACKED_BIAS_ALIGNMENT = 32
ROW_ALIGNMENT = 16
_TABLE_WIDTH = tl.constexpr(SAMPLE_TABLE_WIDTH)
_ROW_ALIGNMENT = tl.constexpr(ROW_ALIGNMENT)


@triton.jit
def _extent(row_ptr, column: tl.constexpr, aligned: tl.constexpr):
    value = tl.load(row_ptr + column)
    if aligned:
        return tl.multiple_of(value, _ROW_ALIGNMENT)
    return value


@triton.jit
def _sample(sample_table_ptr, sample, aligned: tl.constexpr):
    row = sample_table_ptr + tl.cast(sample, tl.int64) * _TABLE_WIDTH
    cell_start = _extent(row, 0, aligned)
    cols = _extent(row, 1, aligned)
    groups = tl.load(row + 2)
    bias_start = _extent(row, 3, aligned)
    bias_groups = tl.load(row + 4)
    bias_group_stride = _extent(row, 5, aligned)
    bias_head_stride = _extent(row, 6, aligned)
    return cell_start, cols, groups, bias_start, bias_groups, bias_group_stride, bias_head_stride


@triton.jit
def _bias_base(bias_ptr, sample_table_ptr, sample, alignment: tl.constexpr):
    offset = tl.load(sample_table_ptr + tl.cast(sample, tl.int64) * _TABLE_WIDTH + 7)
    return bias_ptr + tl.multiple_of(offset, alignment)


@triton.jit
def _copy_shared_bias(
    bias_ptr,
    packed_ptr,
    sample_table_ptr,
    num_samples,
    num_heads,
    transpose: tl.constexpr,
    unpack: tl.constexpr,
    block: tl.constexpr,
):
    for sample in range(tl.program_id(1).to(tl.int64), tl.cast(num_samples, tl.int64), tl.num_programs(1)):
        _, cols, _, bias_start, _, _, head_stride = _sample(sample_table_ptr, sample, False)
        blocks = tl.cdiv(cols, block)
        pitch = blocks * block
        base = _bias_base(packed_ptr, sample_table_ptr, sample, block)
        tile = tl.program_id(0).to(tl.int64)
        while tile < num_heads * blocks * blocks:
            head = tile // (blocks * blocks)
            rows = tile // blocks % blocks * block + tl.arange(0, block)
            keys = tile % blocks * block + tl.arange(0, block)
            matrix = bias_ptr + bias_start + head * head_stride
            mask = (rows[:, None] < cols) & (keys[None, :] < cols)
            offsets = keys[None, :] * cols + rows[:, None] if transpose else rows[:, None] * cols + keys[None, :]
            packed = base + (head * cols + rows[:, None]) * pitch + keys[None, :]
            if unpack:
                values = tl.load(packed, mask=mask, other=0.0)
                tl.store(matrix + offsets, values, mask=mask)
            else:
                values = tl.load(matrix + offsets, mask=mask, other=0.0)
                tl.store(packed, values, mask=rows[:, None] < cols)
            tile += tl.num_programs(0)


@triton.jit
def _bias_sample(bias_ptr, sample_table_ptr, sample, layout: tl.constexpr):
    if layout[2]:
        return _bias_base(bias_ptr, sample_table_ptr, sample, layout[1])
    return bias_ptr


@triton.jit
def _in_range(index, extent, even: tl.constexpr):
    if even:
        return tl.full(index.shape, 1, tl.int1)
    else:
        return index < extent


@triton.jit
def _tile_coordinates(local, blocks, groups, num_heads, head_major: tl.constexpr):
    block = local % blocks
    group_head = local // blocks
    if head_major:
        # Visit all rows of one head before moving on to the next shared bias matrix.
        return block, group_head % groups, group_head // groups
    else:
        return block, group_head // num_heads, group_head % num_heads


@triton.jit
def _first_cell(cell_start, group, cols, cell_stride, transposed: tl.constexpr):
    if transposed:
        return cell_start + group * cell_stride
    return cell_start + group * cols * cell_stride


@triton.jit
def _token_stride(groups, cell_stride, transposed: tl.constexpr):
    if transposed:
        return groups * cell_stride
    else:
        return cell_stride


@triton.jit
def _mask_row(mask_ptr, sample, cell_start, group, cols, groups, cell_stride, layout: tl.constexpr):
    transposed: tl.constexpr = layout[0]
    if layout[1]:
        prefix_shape: tl.constexpr = layout[3]
        prefix_strides: tl.constexpr = layout[4]
        wide: tl.constexpr = layout[7]
        row_stride = tl.cast(layout[5], tl.int64) if wide else layout[5]
        if layout[2]:
            # The packed cell offset includes the flattened static prefix.
            prefix_count: tl.constexpr = layout[6]
            prefix_index = cell_start % prefix_count
            first_cell = _first_cell(cell_start // prefix_count * row_stride, group, cols, row_stride, transposed)
            column_stride = _token_stride(groups, row_stride, transposed)
        else:
            prefix_index = tl.cast(sample, tl.int64)
            first_cell = group * row_stride
            column_stride = tl.cast(layout[6], tl.int64) if wide else layout[6]
        for axis in tl.static_range(len(prefix_shape) - 1, -1, -1):
            if prefix_strides[axis] != 0:
                first_cell += (prefix_index % prefix_shape[axis]) * prefix_strides[axis]
            prefix_index //= prefix_shape[axis]
    else:
        first_cell = _first_cell(cell_start, group, cols, cell_stride, transposed)
        column_stride = _token_stride(groups, cell_stride, transposed)
    return mask_ptr + first_cell, column_stride


@triton.jit
def _row_pointers(base_ptr, first_cell, tokens, token_stride, head, num_heads, head_size: tl.constexpr):
    cells = first_cell + tokens.to(tl.int64) * token_stride
    return base_ptr + (cells * num_heads + head) * head_size


@triton.jit
def _statistic_offsets(cell_start, group, groups, cols, cell_stride, head, num_heads, tokens):
    # Each packed prefix has a disjoint span. Read a head's row statistics at unit stride.
    prefix = cell_start % cell_stride
    start = (cell_start + prefix * (groups * cols - 1)) * num_heads
    row = (head * groups + group) * cols
    return start + row + tokens.to(tl.int64)


@triton.jit
def _tile(row_pointers, lanes):
    return row_pointers[:, None] + lanes[None, :]


@triton.jit
def _bias_pointers(
    bias_ptr,
    bias_start,
    bias_group,
    bias_group_stride,
    head,
    bias_head_stride,
    queries,
    keys,
    cols,
):
    block = bias_ptr + bias_start + bias_group * bias_group_stride + head * bias_head_stride
    return (block + queries.to(tl.int64) * cols)[:, None] + keys[None, :]


@triton.jit
def _bias_tile(
    bias_ptr,
    bias_start,
    bias_group,
    bias_group_stride,
    head,
    bias_head_stride,
    queries,
    keys,
    cols,
    key_mask,
    layout: tl.constexpr,
):
    alignment: tl.constexpr = layout[1]
    if alignment > 1:
        # Only the bias load can read the zero-filled tail. Scores still use the logical key mask.
        pitch = tl.multiple_of(tl.cdiv(cols, alignment) * alignment, alignment)
        if layout[2]:
            first_row = head * cols
        else:
            first_row = (bias_start + bias_group * bias_group_stride + head * bias_head_stride) // cols
        # Clamping keeps the last tile addressable when the load omits the row mask.
        rows = bias_ptr + (first_row + tl.minimum(queries.to(tl.int64), cols - 1)) * pitch
        # A tile width that divides the pitch alignment fits in the zero-padded row.
        return rows[:, None] + keys[None, :], _in_range(keys, pitch, alignment % keys.shape[0] == 0)
    else:
        pointers = _bias_pointers(
            bias_ptr, bias_start, bias_group, bias_group_stride, head, bias_head_stride, queries, keys, cols
        )
        return pointers, key_mask


@triton.jit
def _attention_scores(
    scores,
    bias_tile,
    query_mask,
    key_mask,
    scale,
    bias_layout: tl.constexpr,
    key_major: tl.constexpr = False,
    key_keep=None,
    transpose_bias: tl.constexpr = False,
):
    if bias_layout[0]:
        bias_pointers, columns = bias_tile
        if key_major and not transpose_bias:
            bias = tl.load(tl.trans(bias_pointers), mask=columns[:, None] & query_mask[None, :], other=0.0)
        else:
            rows = key_mask if transpose_bias else query_mask
            # Query-major dK/dV reduces across rows. A copied logit there
            # could overflow exp before its zero upstream is multiplied in.
            output_rows: tl.constexpr = transpose_bias or key_keep is not None
            # Mask duplicate reads of the clamped row for the wider FP32 bias loads.
            half_bias: tl.constexpr = bias_pointers.dtype.element_ty != tl.float32
            reuse_row: tl.constexpr = bias_layout[1] > 1 and output_rows and half_bias
            live = columns[None, :] if reuse_row else rows[:, None] & columns[None, :]
            bias = tl.load(bias_pointers, mask=live, other=0.0)
        scores = tl.fma(scores, scale, bias.to(tl.float32))
    else:
        scores = scores * scale
    if key_keep is not None:
        scores = tl.where(key_keep[:, None] if key_major else key_keep[None, :], scores, MASKED_LOGIT)
    return scores


@triton.jit
def _extend_dot(
    accumulator,
    left_rows,
    right_rows,
    left_live,
    right_live,
    head_size: tl.constexpr,
    block_channel: tl.constexpr,
    input_precision: tl.constexpr,
):
    for start in tl.range(
        block_channel, tile_loop_bound(head_size, block_channel), block_channel, loop_unroll_factor=1
    ):
        channels = start + tl.arange(0, block_channel)
        live = channels < head_size
        lhs = tl.load(_tile(left_rows, channels), left_live[:, None] & live[None, :], 0)
        rhs = tl.load(_tile(right_rows, channels), right_live[:, None] & live[None, :], 0)
        accumulator = tl.dot(lhs, tl.trans(rhs), accumulator, input_precision=input_precision)
    return accumulator


@triton.jit
def _attend(
    query_ptr,
    key_ptr,
    value_ptr,
    mask_ptr,
    bias_ptr,
    output_ptr,
    public_output_ptr,
    lse_ptr,
    sample_table_ptr,
    num_samples,
    cell_stride,
    num_heads,
    scale,
    head_size: tl.constexpr,
    has_mask: tl.constexpr,
    bias_layout: tl.constexpr,
    qkv_transposed: tl.constexpr,
    mask_layout: tl.constexpr,
    aligned: tl.constexpr,
    even: tl.constexpr,
    write_lse: tl.constexpr,
    block_query: tl.constexpr,
    block_key: tl.constexpr,
    block_channel: tl.constexpr,
    input_precision: tl.constexpr,
    fuse_value_accumulator: tl.constexpr,
    wide_indices: tl.constexpr,
    head_major: tl.constexpr,
) -> None:
    index_type: tl.constexpr = tl.int64 if wide_indices else tl.int32
    value_dtype: tl.constexpr = value_ptr.dtype.element_ty

    query_lanes = tl.arange(0, block_query)
    key_lanes = tl.arange(0, block_key)
    channels = tl.arange(0, block_channel)
    channel_mask = _in_range(channels, head_size, block_channel == head_size)

    cell_stride = tl.cast(cell_stride, tl.int64)
    for sample in range(tl.program_id(1).to(index_type), tl.cast(num_samples, index_type), tl.num_programs(1)):
        tile = tl.program_id(0).to(tl.int64)
        cell_start, cols, groups, bias_start, bias_groups, bias_group_stride, bias_head_stride = _sample(
            sample_table_ptr, sample, aligned
        )
        sample_bias = _bias_sample(bias_ptr, sample_table_ptr, sample, bias_layout)
        query_blocks = tl.cdiv(cols, block_query)
        tiles_end = groups * num_heads * query_blocks
        token_cols = tl.cast(cols, index_type)
        token_stride = _token_stride(groups, cell_stride, qkv_transposed)
        key_advance = block_key * token_stride * num_heads * head_size

        while tile < tiles_end:
            query_block, group, head = _tile_coordinates(tile, query_blocks, groups, num_heads, head_major)
            bias_group = tl.where(bias_groups == 1, 0, group)
            queries = query_block.to(index_type) * block_query + query_lanes
            query_mask = _in_range(queries, token_cols, even)
            first_cell = _first_cell(cell_start, group, cols, cell_stride, qkv_transposed)
            query_rows = _row_pointers(query_ptr, first_cell, queries, token_stride, head, num_heads, head_size)
            query_first = tl.load(
                _tile(query_rows, channels), mask=query_mask[:, None] & channel_mask[None, :], other=0.0
            )
            key_rows = _row_pointers(key_ptr, first_cell, key_lanes, token_stride, head, num_heads, head_size)
            value_rows = _row_pointers(value_ptr, first_cell, key_lanes, token_stride, head, num_heads, head_size)
            output_rows = _row_pointers(output_ptr, first_cell, queries, token_stride, head, num_heads, head_size)
            if public_output_ptr is not None:
                public_rows = _row_pointers(
                    public_output_ptr, first_cell, queries, token_stride, head, num_heads, head_size
                )
            mask_row, mask_stride = _mask_row(
                mask_ptr, sample, cell_start, group, cols, groups, cell_stride, mask_layout
            )

            for feature_start in tl.range(
                0, tile_loop_bound(head_size, block_channel), block_channel, loop_unroll_factor=1
            ):
                features = feature_start + channels
                feature_mask = _in_range(features, head_size, block_channel == head_size)
                k_cur = key_rows
                v_cur = value_rows
                max_score = tl.full((block_query,), MASKED_LOGIT, tl.float32)
                normalizer = tl.zeros((block_query,), tl.float32)
                value_mass = tl.zeros((block_query,), tl.float32)
                accumulator = tl.zeros((block_query, block_channel), tl.float32)

                for key_start in range(0, token_cols, block_key):
                    key_start = tl.multiple_of(key_start, block_key)
                    keys = key_start + key_lanes
                    key_mask = _in_range(keys, token_cols, even)
                    key_keep = key_mask
                    if has_mask:
                        key_keep &= tl.load(mask_row + keys * mask_stride, mask=key_mask, other=0).to(tl.int1)
                    kv_mask = key_keep[:, None] & channel_mask[None, :]
                    kv_feat_mask = key_keep[:, None] & feature_mask[None, :]
                    key = tl.load(_tile(k_cur, channels), mask=kv_mask, other=0.0)
                    if not fuse_value_accumulator:
                        value = tl.load(_tile(v_cur, features), mask=kv_feat_mask, other=0.0)
                    scores = tl.dot(query_first, tl.trans(key), input_precision=input_precision)
                    scores = _extend_dot(
                        scores, query_rows, k_cur, query_mask, key_keep, head_size, block_channel, input_precision
                    )
                    bias_coordinates = _bias_tile(
                        sample_bias,
                        bias_start,
                        bias_group,
                        bias_group_stride,
                        head,
                        bias_head_stride,
                        queries,
                        keys,
                        cols,
                        key_mask,
                        bias_layout,
                    )
                    scores = _attention_scores(
                        scores,
                        bias_coordinates,
                        query_mask,
                        key_mask,
                        scale,
                        bias_layout,
                        key_keep=key_keep,
                    )
                    weights, old_weight, max_score, normalizer, value_mass = attention_value_weights(
                        scores, max_score, normalizer, value_mass, value_dtype
                    )
                    if fuse_value_accumulator:
                        value = tl.load(_tile(v_cur, features), mask=kv_feat_mask, other=0.0)
                    accumulator = attention_value_update(
                        accumulator, weights, old_weight, value, input_precision, fuse_value_accumulator
                    )
                    k_cur += key_advance
                    v_cur += key_advance

                live = query_mask[:, None] & feature_mask[None, :]
                output = normalize_attention_output(accumulator, value_mass, value_dtype)
                tl.store(_tile(output_rows, features), output, live)
                if public_output_ptr is not None:
                    tl.store(_tile(public_rows, features), output, live)
                if write_lse and feature_start == 0:
                    lse = pack_softmax_statistics(max_score, normalizer)
                    offsets = _statistic_offsets(cell_start, group, groups, cols, cell_stride, head, num_heads, queries)
                    tl.store(lse_ptr + offsets, lse, mask=query_mask)
            tile += tl.num_programs(0)


@triton.jit
def _forward(
    query_ptr,
    key_ptr,
    value_ptr,
    mask_ptr,
    bias_ptr,
    output_ptr,
    public_output_ptr,
    lse_ptr,
    sample_table_ptr,
    num_samples,
    cell_stride,
    num_heads,
    scale,
    head_size: tl.constexpr,
    has_mask: tl.constexpr,
    bias_layout: tl.constexpr,
    qkv_transposed: tl.constexpr,
    mask_layout: tl.constexpr,
    aligned: tl.constexpr,
    even: tl.constexpr,
    block_query: tl.constexpr,
    block_key: tl.constexpr,
    block_channel: tl.constexpr,
    input_precision: tl.constexpr,
    fuse_value_accumulator: tl.constexpr,
    wide_indices: tl.constexpr,
    head_major: tl.constexpr,
) -> None:
    _attend(
        query_ptr,
        key_ptr,
        value_ptr,
        mask_ptr,
        bias_ptr,
        output_ptr,
        public_output_ptr,
        lse_ptr,
        sample_table_ptr,
        num_samples,
        cell_stride,
        num_heads,
        scale,
        head_size,
        has_mask,
        bias_layout,
        qkv_transposed,
        mask_layout,
        aligned,
        even,
        True,
        block_query,
        block_key,
        block_channel,
        input_precision,
        fuse_value_accumulator,
        wide_indices,
        head_major,
    )


@triton.jit
def _inference(
    query_ptr,
    key_ptr,
    value_ptr,
    mask_ptr,
    bias_ptr,
    output_ptr,
    sample_table_ptr,
    num_samples,
    cell_stride,
    num_heads,
    scale,
    head_size: tl.constexpr,
    has_mask: tl.constexpr,
    bias_layout: tl.constexpr,
    qkv_transposed: tl.constexpr,
    mask_layout: tl.constexpr,
    aligned: tl.constexpr,
    even: tl.constexpr,
    block_query: tl.constexpr,
    block_key: tl.constexpr,
    block_channel: tl.constexpr,
    input_precision: tl.constexpr,
    fuse_value_accumulator: tl.constexpr,
    wide_indices: tl.constexpr,
    head_major: tl.constexpr,
) -> None:
    _attend(
        query_ptr,
        key_ptr,
        value_ptr,
        mask_ptr,
        bias_ptr,
        output_ptr,
        None,
        output_ptr,
        sample_table_ptr,
        num_samples,
        cell_stride,
        num_heads,
        scale,
        head_size,
        has_mask,
        bias_layout,
        qkv_transposed,
        mask_layout,
        aligned,
        even,
        False,
        block_query,
        block_key,
        block_channel,
        input_precision,
        fuse_value_accumulator,
        wide_indices,
        head_major,
    )


@triton.jit
def _extend_row_dot(
    accumulator,
    left_rows,
    right_rows,
    row_live,
    head_size: tl.constexpr,
    block_channel: tl.constexpr,
):
    for start in tl.range(
        block_channel, tile_loop_bound(head_size, block_channel), block_channel, loop_unroll_factor=1
    ):
        channels = start + tl.arange(0, block_channel)
        live = row_live[:, None] & (channels < head_size)[None, :]
        lhs = tl.load(_tile(left_rows, channels), live, 0).to(tl.float32)
        rhs = tl.load(_tile(right_rows, channels), live, 0).to(tl.float32)
        accumulator += tl.sum(lhs * rhs, axis=1)
    return accumulator


@triton.jit
def _backward_query(
    query_ptr,
    key_ptr,
    value_ptr,
    mask_ptr,
    bias_ptr,
    lse_ptr,
    output_ptr,
    delta_ptr,
    upstream_ptr,
    grad_query_ptr,
    sample_table_ptr,
    num_samples,
    cell_stride,
    num_heads,
    scale,
    head_size: tl.constexpr,
    has_mask: tl.constexpr,
    bias_layout: tl.constexpr,
    qkv_transposed: tl.constexpr,
    upstream_transposed: tl.constexpr,
    mask_layout: tl.constexpr,
    aligned: tl.constexpr,
    even: tl.constexpr,
    need_grad_query: tl.constexpr,
    block_query: tl.constexpr,
    block_key: tl.constexpr,
    block_channel: tl.constexpr,
    input_precision: tl.constexpr,
    wide_indices: tl.constexpr,
    head_major: tl.constexpr,
) -> None:
    index_type: tl.constexpr = tl.int64 if wide_indices else tl.int32

    query_lanes = tl.arange(0, block_query)
    key_lanes = tl.arange(0, block_key)
    channels = tl.arange(0, block_channel)
    channel_mask = _in_range(channels, head_size, block_channel == head_size)

    cell_stride = tl.cast(cell_stride, tl.int64)
    for sample in range(tl.program_id(1).to(index_type), tl.cast(num_samples, index_type), tl.num_programs(1)):
        tile = tl.program_id(0).to(tl.int64)
        cell_start, cols, groups, bias_start, bias_groups, bias_group_stride, bias_head_stride = _sample(
            sample_table_ptr, sample, aligned
        )
        sample_bias = _bias_sample(bias_ptr, sample_table_ptr, sample, bias_layout)
        query_blocks = tl.cdiv(cols, block_query)
        tiles_end = groups * num_heads * query_blocks
        token_cols = tl.cast(cols, index_type)
        token_stride = _token_stride(groups, cell_stride, qkv_transposed)
        upstream_stride = _token_stride(groups, cell_stride, upstream_transposed)
        key_advance = block_key * token_stride * num_heads * head_size

        while tile < tiles_end:
            query_block, group, head = _tile_coordinates(tile, query_blocks, groups, num_heads, head_major)
            bias_group = tl.where(bias_groups == 1, 0, group)
            queries = query_block.to(index_type) * block_query + query_lanes
            query_mask = _in_range(queries, token_cols, even)
            load_mask = query_mask[:, None] & channel_mask[None, :]
            first_cell = _first_cell(cell_start, group, cols, cell_stride, qkv_transposed)
            upstream_cell = _first_cell(cell_start, group, cols, cell_stride, upstream_transposed)
            upstream_rows = _row_pointers(
                upstream_ptr, upstream_cell, queries, upstream_stride, head, num_heads, head_size
            )
            upstream_first = tl.load(_tile(upstream_rows, channels), mask=load_mask, other=0.0)
            offsets = _statistic_offsets(cell_start, group, groups, cols, cell_stride, head, num_heads, queries)
            delta_rows = delta_ptr + offsets
            output_rows = _row_pointers(output_ptr, first_cell, queries, token_stride, head, num_heads, head_size)
            output = tl.load(_tile(output_rows, channels), mask=load_mask, other=0.0)
            delta = tl.sum(output.to(tl.float32) * upstream_first.to(tl.float32), axis=1)
            delta = _extend_row_dot(delta, output_rows, upstream_rows, query_mask, head_size, block_channel)
            tl.store(delta_rows, delta, mask=query_mask)

            if need_grad_query:
                query_rows = _row_pointers(query_ptr, first_cell, queries, token_stride, head, num_heads, head_size)
                query_first = tl.load(_tile(query_rows, channels), mask=load_mask, other=0.0)
                lse_rows = lse_ptr + offsets
                center, log_mass = unpack_softmax_statistics(tl.load(lse_rows, mask=query_mask, other=0))
                key_rows = _row_pointers(key_ptr, first_cell, key_lanes, token_stride, head, num_heads, head_size)
                value_rows = _row_pointers(value_ptr, first_cell, key_lanes, token_stride, head, num_heads, head_size)
                mask_row, mask_stride = _mask_row(
                    mask_ptr, sample, cell_start, group, cols, groups, cell_stride, mask_layout
                )
                grad_query_rows = _row_pointers(
                    grad_query_ptr, first_cell, queries, token_stride, head, num_heads, head_size
                )

                for feature_start in tl.range(
                    0, tile_loop_bound(head_size, block_channel), block_channel, loop_unroll_factor=1
                ):
                    features = feature_start + channels
                    feature_mask = _in_range(features, head_size, block_channel == head_size)
                    k_cur = key_rows
                    v_cur = value_rows
                    grad_query = tl.zeros((block_query, block_channel), tl.float32)

                    for key_start in range(0, token_cols, block_key):
                        key_start = tl.multiple_of(key_start, block_key)
                        keys = key_start + key_lanes
                        key_mask = _in_range(keys, token_cols, even)
                        if has_mask:
                            key_keep = tl.load(mask_row + keys * mask_stride, mask=key_mask, other=0).to(tl.int1)
                        else:
                            key_keep = key_mask
                        kv_mask = key_keep[:, None] & channel_mask[None, :]
                        key = tl.load(_tile(k_cur, channels), mask=kv_mask, other=0.0)
                        value = tl.load(_tile(v_cur, channels), mask=kv_mask, other=0.0)
                        bias_coordinates = _bias_tile(
                            sample_bias,
                            bias_start,
                            bias_group,
                            bias_group_stride,
                            head,
                            bias_head_stride,
                            queries,
                            keys,
                            cols,
                            key_mask,
                            bias_layout,
                        )
                        scores = tl.dot(query_first, tl.trans(key), input_precision=input_precision)
                        scores = _extend_dot(
                            scores, query_rows, k_cur, query_mask, key_keep, head_size, block_channel, input_precision
                        )
                        scores = _attention_scores(
                            scores,
                            bias_coordinates,
                            query_mask,
                            key_mask,
                            scale,
                            bias_layout,
                            key_keep=key_keep,
                        )
                        probabilities = attention_probabilities(scores, center[:, None], log_mass[:, None])
                        grad_probabilities = tl.dot(upstream_first, tl.trans(value), input_precision=input_precision)
                        grad_probabilities = _extend_dot(
                            grad_probabilities,
                            upstream_rows,
                            v_cur,
                            query_mask,
                            key_keep,
                            head_size,
                            block_channel,
                            input_precision,
                        )
                        grad_scores = attention_score_gradient(
                            scores, probabilities, grad_probabilities, delta[:, None]
                        )
                        if head_size > block_channel:
                            key_feat = tl.load(
                                _tile(k_cur, features),
                                mask=key_keep[:, None] & feature_mask[None, :],
                                other=0.0,
                            )
                        else:
                            key_feat = key
                        grad_query = attention_score_dot(grad_scores, key_feat, input_precision, grad_query)
                        k_cur += key_advance
                        v_cur += key_advance

                    tl.store(
                        _tile(grad_query_rows, features),
                        grad_query * scale,
                        mask=query_mask[:, None] & feature_mask[None, :],
                    )
            tile += tl.num_programs(0)


@triton.jit
def _backward_key_value_tile(
    query_ptr,
    key_ptr,
    value_ptr,
    mask_ptr,
    bias_ptr,
    lse_ptr,
    delta_ptr,
    upstream_ptr,
    grad_key_ptr,
    grad_value_ptr,
    cell_start,
    cols,
    groups,
    bias_start,
    bias_group,
    bias_group_stride,
    bias_head_stride,
    cell_stride,
    head,
    group,
    key_block,
    num_heads,
    scale,
    head_size: tl.constexpr,
    has_mask: tl.constexpr,
    bias_layout: tl.constexpr,
    qkv_transposed: tl.constexpr,
    upstream_transposed: tl.constexpr,
    mask_layout: tl.constexpr,
    even: tl.constexpr,
    need_grad_key: tl.constexpr,
    need_grad_value: tl.constexpr,
    block_query: tl.constexpr,
    block_key: tl.constexpr,
    block_channel: tl.constexpr,
    input_precision: tl.constexpr,
    key_major: tl.constexpr,
    transpose_bias: tl.constexpr,
    wide_indices: tl.constexpr,
    sample=None,
) -> None:
    index_type: tl.constexpr = tl.int64 if wide_indices else tl.int32
    query_lanes = tl.arange(0, block_query)
    key_lanes = tl.arange(0, block_key)
    channels = tl.arange(0, block_channel)
    channel_mask = _in_range(channels, head_size, block_channel == head_size)

    token_cols = tl.cast(cols, index_type)
    token_stride = _token_stride(groups, cell_stride, qkv_transposed)
    query_advance = block_query * token_stride * num_heads * head_size
    upstream_stride = _token_stride(groups, cell_stride, upstream_transposed)
    upstream_advance = block_query * upstream_stride * num_heads * head_size

    key_start = key_block.to(index_type) * block_key
    keys = key_start + key_lanes
    key_mask = _in_range(keys, token_cols, even)
    kv_mask = key_mask[:, None] & channel_mask[None, :]
    first_cell = _first_cell(cell_start, group, cols, cell_stride, qkv_transposed)
    key_rows = _row_pointers(key_ptr, first_cell, keys, token_stride, head, num_heads, head_size)
    value_rows = _row_pointers(value_ptr, first_cell, keys, token_stride, head, num_heads, head_size)
    mask_row, mask_stride = _mask_row(mask_ptr, sample, cell_start, group, cols, groups, cell_stride, mask_layout)
    mask_pointers = mask_row + keys * mask_stride
    key_keep = key_mask
    if has_mask:
        key_keep &= tl.load(mask_pointers, mask=key_mask, other=0).to(tl.int1)
    key_first = tl.load(_tile(key_rows, channels), mask=kv_mask & key_keep[:, None], other=0.0)
    if need_grad_key:
        value_first = tl.load(_tile(value_rows, channels), mask=kv_mask & key_keep[:, None], other=0.0)
    query_rows = _row_pointers(query_ptr, first_cell, query_lanes, token_stride, head, num_heads, head_size)
    upstream_cell = _first_cell(cell_start, group, cols, cell_stride, upstream_transposed)
    upstream_rows = _row_pointers(upstream_ptr, upstream_cell, query_lanes, upstream_stride, head, num_heads, head_size)
    offsets = _statistic_offsets(cell_start, group, groups, cols, cell_stride, head, num_heads, query_lanes)
    lse_rows = lse_ptr + offsets
    delta_rows = delta_ptr + offsets
    grad_key_rows = _row_pointers(grad_key_ptr, first_cell, keys, token_stride, head, num_heads, head_size)
    grad_value_rows = _row_pointers(grad_value_ptr, first_cell, keys, token_stride, head, num_heads, head_size)

    for feature_start in tl.range(0, tile_loop_bound(head_size, block_channel), block_channel, loop_unroll_factor=1):
        features = feature_start + channels
        feature_mask = _in_range(features, head_size, block_channel == head_size)
        kv_feat_mask = key_mask[:, None] & feature_mask[None, :]
        q_cur = query_rows
        up_cur = upstream_rows
        lse_cur = lse_rows
        delta_cur = delta_rows
        grad_key = tl.zeros((block_key, block_channel), tl.float32)
        grad_value = tl.zeros((block_key, block_channel), tl.float32)

        for query_start in range(0, token_cols, block_query):
            query_start = tl.multiple_of(query_start, block_query)
            queries = query_start + query_lanes
            query_mask = _in_range(queries, token_cols, even)
            load_mask = query_mask[:, None] & channel_mask[None, :]
            query_first = tl.load(_tile(q_cur, channels), mask=load_mask, other=0.0)
            if need_grad_key or head_size <= block_channel:
                upstream_first = tl.load(_tile(up_cur, channels), mask=load_mask, other=0.0)
            center, log_mass = unpack_softmax_statistics(tl.load(lse_cur, mask=query_mask, other=0))
            if need_grad_key:
                delta = tl.load(delta_cur, mask=query_mask, other=0.0)
            # The key-major tile feeds the dK and dV products in their native orientation.
            if key_major:
                dot_scores = tl.dot(key_first, tl.trans(query_first), input_precision=input_precision)
                dot_scores = _extend_dot(
                    dot_scores, key_rows, q_cur, key_keep, query_mask, head_size, block_channel, input_precision
                )
                reference, normalization = center[None, :], log_mass[None, :]
            else:
                dot_scores = tl.dot(query_first, tl.trans(key_first), input_precision=input_precision)
                dot_scores = _extend_dot(
                    dot_scores, q_cur, key_rows, query_mask, key_keep, head_size, block_channel, input_precision
                )
                reference, normalization = center[:, None], log_mass[:, None]
            # Each key has independent accumulators. Mask their outputs at
            # writeback, while retaining the score mask from a negative-infinite bias.
            scores = _attention_scores(
                dot_scores,
                _bias_tile(
                    bias_ptr,
                    bias_start,
                    bias_group,
                    bias_group_stride,
                    head,
                    bias_head_stride,
                    keys if transpose_bias else queries,
                    queries if transpose_bias else keys,
                    cols,
                    query_mask if transpose_bias else key_mask,
                    bias_layout,
                ),
                query_mask,
                key_mask,
                scale,
                bias_layout,
                key_major,
                transpose_bias=transpose_bias,
            )
            probabilities = attention_probabilities(scores, reference, normalization)
            if need_grad_key:
                if key_major:
                    grad_probabilities = tl.dot(value_first, tl.trans(upstream_first), input_precision=input_precision)
                    grad_probabilities = _extend_dot(
                        grad_probabilities,
                        value_rows,
                        up_cur,
                        key_keep,
                        query_mask,
                        head_size,
                        block_channel,
                        input_precision,
                    )
                    grad_scores = attention_score_gradient(scores, probabilities, grad_probabilities, delta[None, :])
                else:
                    grad_probabilities = tl.dot(upstream_first, tl.trans(value_first), input_precision=input_precision)
                    grad_probabilities = _extend_dot(
                        grad_probabilities,
                        up_cur,
                        value_rows,
                        query_mask,
                        key_keep,
                        head_size,
                        block_channel,
                        input_precision,
                    )
                    grad_scores = attention_score_gradient(scores, probabilities, grad_probabilities, delta[:, None])
                    grad_scores = tl.trans(grad_scores)
            if need_grad_value:
                value_scores = probabilities
                if not key_major:
                    value_scores = tl.trans(value_scores)
            if need_grad_key:
                if head_size > block_channel:
                    query_feat = tl.load(
                        _tile(q_cur, features), mask=query_mask[:, None] & feature_mask[None, :], other=0.0
                    )
                else:
                    query_feat = query_first
                grad_key = attention_score_dot(grad_scores, query_feat, input_precision, grad_key)
            if need_grad_value:
                if head_size > block_channel:
                    upstream_feat = tl.load(
                        _tile(up_cur, features), mask=query_mask[:, None] & feature_mask[None, :], other=0.0
                    )
                else:
                    upstream_feat = upstream_first
                grad_value = attention_probability_dot(value_scores, upstream_feat, input_precision, grad_value)
            q_cur += query_advance
            up_cur += upstream_advance
            lse_cur += block_query
            delta_cur += block_query

        if need_grad_key:
            grad_key = tl.where(key_keep[:, None], grad_key * scale, 0.0)
            tl.store(_tile(grad_key_rows, features), grad_key, mask=kv_feat_mask)
        if need_grad_value:
            tl.store(_tile(grad_value_rows, features), tl.where(key_keep[:, None], grad_value, 0.0), mask=kv_feat_mask)


@triton.jit
def _backward_key_value(
    query_ptr,
    key_ptr,
    value_ptr,
    mask_ptr,
    bias_ptr,
    lse_ptr,
    delta_ptr,
    upstream_ptr,
    grad_key_ptr,
    grad_value_ptr,
    sample_table_ptr,
    num_samples,
    cell_stride,
    num_heads,
    scale,
    head_size: tl.constexpr,
    has_mask: tl.constexpr,
    bias_layout: tl.constexpr,
    qkv_transposed: tl.constexpr,
    upstream_transposed: tl.constexpr,
    mask_layout: tl.constexpr,
    aligned: tl.constexpr,
    even: tl.constexpr,
    need_grad_key: tl.constexpr,
    need_grad_value: tl.constexpr,
    block_query: tl.constexpr,
    block_key: tl.constexpr,
    block_channel: tl.constexpr,
    input_precision: tl.constexpr,
    key_major: tl.constexpr,
    transpose_bias: tl.constexpr,
    wide_indices: tl.constexpr,
    head_major: tl.constexpr,
) -> None:
    index_type: tl.constexpr = tl.int64 if wide_indices else tl.int32

    cell_stride = tl.cast(cell_stride, tl.int64)
    for sample in range(tl.program_id(1).to(index_type), tl.cast(num_samples, index_type), tl.num_programs(1)):
        tile = tl.program_id(0).to(tl.int64)
        cell_start, cols, groups, bias_start, bias_groups, bias_group_stride, bias_head_stride = _sample(
            sample_table_ptr, sample, aligned
        )
        sample_bias = _bias_sample(bias_ptr, sample_table_ptr, sample, bias_layout)
        key_blocks = tl.cdiv(cols, block_key)
        tiles_end = groups * num_heads * key_blocks

        while tile < tiles_end:
            key_block, group, head = _tile_coordinates(tile, key_blocks, groups, num_heads, head_major)
            bias_group = tl.where(bias_groups == 1, 0, group)
            _backward_key_value_tile(
                query_ptr,
                key_ptr,
                value_ptr,
                mask_ptr,
                sample_bias,
                lse_ptr,
                delta_ptr,
                upstream_ptr,
                grad_key_ptr,
                grad_value_ptr,
                cell_start,
                cols,
                groups,
                bias_start,
                bias_group,
                bias_group_stride,
                bias_head_stride,
                cell_stride,
                head,
                group,
                key_block,
                num_heads,
                scale,
                head_size,
                has_mask,
                bias_layout,
                qkv_transposed,
                upstream_transposed,
                mask_layout,
                even,
                need_grad_key,
                need_grad_value,
                block_query,
                block_key,
                block_channel,
                input_precision,
                key_major,
                transpose_bias,
                wide_indices,
                sample=sample,
            )
            tile += tl.num_programs(0)


@triton.jit
def _shared_bias_tile(
    query_ptr,
    key_ptr,
    value_ptr,
    mask_ptr,
    bias_ptr,
    lse_ptr,
    delta_ptr,
    upstream_ptr,
    grad_bias_ptr,
    sample,
    cell_start,
    cols,
    groups,
    bias_start,
    bias_group,
    bias_group_stride,
    bias_head_stride,
    first_group,
    group_count,
    cell_stride,
    head,
    query_block,
    key_block,
    num_heads,
    scale,
    head_size: tl.constexpr,
    has_mask: tl.constexpr,
    bias_layout: tl.constexpr,
    qkv_transposed: tl.constexpr,
    upstream_transposed: tl.constexpr,
    mask_layout: tl.constexpr,
    even: tl.constexpr,
    grad_alignment: tl.constexpr,
    block_query: tl.constexpr,
    block_key: tl.constexpr,
    block_channel: tl.constexpr,
    input_precision: tl.constexpr,
    short_live: tl.constexpr,
    group_stages: tl.constexpr,
    wide_indices: tl.constexpr,
) -> None:
    index_type: tl.constexpr = tl.int64 if wide_indices else tl.int32
    token_cols = tl.cast(cols, index_type)
    token_stride = _token_stride(groups, cell_stride, qkv_transposed)
    upstream_stride = _token_stride(groups, cell_stride, upstream_transposed)
    queries = query_block.to(index_type) * block_query + tl.arange(0, block_query)
    keys = key_block.to(index_type) * block_key + tl.arange(0, block_key)
    channels = tl.arange(0, block_channel)
    channel_mask = _in_range(channels, head_size, block_channel == head_size)
    query_mask = _in_range(queries, token_cols, even)
    key_mask = _in_range(keys, token_cols, even)
    bias_pointers, bias_keys = _bias_tile(
        bias_ptr,
        bias_start,
        bias_group,
        bias_group_stride,
        head,
        bias_head_stride,
        queries,
        keys,
        cols,
        key_mask,
        bias_layout,
    )
    bias = tl.load(bias_pointers, mask=query_mask[:, None] & bias_keys[None, :], other=0.0).to(tl.float32)
    grad_bias = tl.zeros((block_query, block_key), tl.float32)

    # This tile reduces over groups only. Reads outside either token axis
    # can reuse a valid lane because those outputs are excluded at the store.
    read_queries = tl.where(query_mask, queries, 0)
    read_keys = tl.where(key_mask, keys, 0)

    # Pipeline mask and statistic reads along with the two matrix products.
    for group in tl.range(first_group, first_group + group_count, num_stages=group_stages):
        first_cell = _first_cell(cell_start, group, cols, cell_stride, qkv_transposed)
        query_rows = _row_pointers(query_ptr, first_cell, read_queries, token_stride, head, num_heads, head_size)
        key_rows = _row_pointers(key_ptr, first_cell, read_keys, token_stride, head, num_heads, head_size)
        value_rows = _row_pointers(value_ptr, first_cell, read_keys, token_stride, head, num_heads, head_size)
        upstream_cell = _first_cell(cell_start, group, cols, cell_stride, upstream_transposed)
        upstream_rows = _row_pointers(
            upstream_ptr, upstream_cell, read_queries, upstream_stride, head, num_heads, head_size
        )
        key_keep = tl.full((block_key,), 1, tl.int1)
        if has_mask:
            mask_row, mask_stride = _mask_row(
                mask_ptr, sample, cell_start, group, cols, groups, cell_stride, mask_layout
            )
            key_keep = tl.load(mask_row + read_keys * mask_stride).to(tl.int1)
        # Each bias element reduces over groups only. Mask it when accumulating, so
        # the in-bounds K/V loads need not wait for the Boolean key mask.
        if short_live:
            query = tl.load(_tile(query_rows, channels), mask=channel_mask[None, :], other=0.0)
            key = tl.load(_tile(key_rows, channels), mask=channel_mask[None, :], other=0.0)
            dot_scores = tl.dot(query, tl.trans(key), input_precision=input_precision)
            dot_scores = _extend_dot(
                dot_scores, query_rows, key_rows, query_mask, key_keep, head_size, block_channel, input_precision
            )
        else:
            element_bytes: tl.constexpr = 4 if query_ptr.dtype.element_ty == tl.float32 else 2
            operand_bytes: tl.constexpr = 2 * (block_query + block_key) * block_channel * element_bytes
            stream_compensated: tl.constexpr = (
                query_ptr.dtype.element_ty == tl.float32
                and (
                    input_precision == "tf32x3"
                    or input_precision == "bf16x9"
                    or input_precision == "bf16x6"
                    or input_precision == "bf16x3"
                )
                and operand_bytes >= 65536
            )
            stream_native: tl.constexpr = query_ptr.dtype.element_ty != tl.float32 and (
                operand_bytes >= 98304 or block_channel >= 256
            )
            if stream_compensated or stream_native:
                dot_scores = tl.zeros((block_query, block_key), tl.float32)
                grad_probabilities = tl.zeros((block_query, block_key), tl.float32)
                for channel_start in tl.range(0, tile_loop_bound(head_size, 32), 32, loop_unroll_factor=1):
                    tile_channels = channel_start + tl.arange(0, 32)
                    tile_channel_mask = tile_channels < head_size
                    q_chunk = tl.load(
                        _tile(query_rows, tile_channels),
                        mask=query_mask[:, None] & tile_channel_mask[None, :],
                        other=0.0,
                    )
                    k_chunk = tl.load(
                        _tile(key_rows, tile_channels),
                        mask=key_keep[:, None] & tile_channel_mask[None, :],
                        other=0.0,
                    )
                    dot_scores += tl.dot(q_chunk, tl.trans(k_chunk), input_precision=input_precision)
                    up_chunk = tl.load(
                        _tile(upstream_rows, tile_channels),
                        mask=query_mask[:, None] & tile_channel_mask[None, :],
                        other=0.0,
                    )
                    v_chunk = tl.load(
                        _tile(value_rows, tile_channels),
                        mask=key_keep[:, None] & tile_channel_mask[None, :],
                        other=0.0,
                    )
                    grad_probabilities += tl.dot(up_chunk, tl.trans(v_chunk), input_precision=input_precision)
            else:
                query = tl.load(_tile(query_rows, channels), mask=channel_mask[None, :], other=0.0)
                key = tl.load(_tile(key_rows, channels), mask=channel_mask[None, :], other=0.0)
                value = tl.load(_tile(value_rows, channels), mask=channel_mask[None, :], other=0.0)
                upstream = tl.load(_tile(upstream_rows, channels), mask=channel_mask[None, :], other=0.0)
                dot_scores = tl.dot(query, tl.trans(key), input_precision=input_precision)
                dot_scores = _extend_dot(
                    dot_scores, query_rows, key_rows, query_mask, key_keep, head_size, block_channel, input_precision
                )
                grad_probabilities = tl.dot(upstream, tl.trans(value), input_precision=input_precision)
                grad_probabilities = _extend_dot(
                    grad_probabilities,
                    upstream_rows,
                    value_rows,
                    query_mask,
                    key_keep,
                    head_size,
                    block_channel,
                    input_precision,
                )
        offsets = _statistic_offsets(cell_start, group, groups, cols, cell_stride, head, num_heads, read_queries)
        lse_rows = lse_ptr + offsets
        delta_rows = delta_ptr + offsets
        center, log_mass = unpack_softmax_statistics(tl.load(lse_rows))
        delta = tl.load(delta_rows)
        scores = tl.fma(dot_scores, scale, bias)
        probabilities = attention_probabilities(scores, center[:, None], log_mass[:, None])
        if short_live:
            upstream = tl.load(_tile(upstream_rows, channels), mask=channel_mask[None, :], other=0.0)
            value = tl.load(_tile(value_rows, channels), mask=channel_mask[None, :], other=0.0)
            grad_probabilities = tl.dot(upstream, tl.trans(value), input_precision=input_precision)
            grad_probabilities = _extend_dot(
                grad_probabilities,
                upstream_rows,
                value_rows,
                query_mask,
                key_keep,
                head_size,
                block_channel,
                input_precision,
            )
        active = key_keep[None, :] & (scores != MASKED_LOGIT)
        grad_scores = probabilities * (grad_probabilities - delta[:, None])
        grad_bias += tl.where(active, grad_scores, 0.0)

    if grad_alignment > 1:
        # Writing whole vectors into scratch keeps the accumulator layout independent
        # of the last logical key. The unpack discards all padding.
        pitch = tl.multiple_of(tl.cdiv(cols, grad_alignment) * grad_alignment, grad_alignment)
        rows = grad_bias_ptr + (head * cols + queries.to(tl.int64)) * pitch
        grad_pointers = rows[:, None] + keys[None, :]
        grad_keys = keys < pitch
    else:
        grad_pointers = _bias_pointers(
            grad_bias_ptr, bias_start, bias_group, bias_group_stride, head, bias_head_stride, queries, keys, cols
        )
        grad_keys = key_mask
    tl.store(grad_pointers, grad_bias, mask=query_mask[:, None] & grad_keys[None, :])


@triton.jit
def _backward_shared_bias(
    query_ptr,
    key_ptr,
    value_ptr,
    mask_ptr,
    bias_ptr,
    lse_ptr,
    delta_ptr,
    upstream_ptr,
    grad_bias_ptr,
    sample_table_ptr,
    num_samples,
    cell_stride,
    num_heads,
    scale,
    head_size: tl.constexpr,
    has_mask: tl.constexpr,
    bias_layout: tl.constexpr,
    qkv_transposed: tl.constexpr,
    upstream_transposed: tl.constexpr,
    mask_layout: tl.constexpr,
    aligned: tl.constexpr,
    even: tl.constexpr,
    grad_alignment: tl.constexpr,
    block_query: tl.constexpr,
    block_key: tl.constexpr,
    block_channel: tl.constexpr,
    include_full_bias: tl.constexpr,
    short_live: tl.constexpr,
    group_stages: tl.constexpr,
    query_group_size: tl.constexpr,
    input_precision: tl.constexpr,
    wide_indices: tl.constexpr,
) -> None:
    index_type: tl.constexpr = tl.int64 if wide_indices else tl.int32

    cell_stride = tl.cast(cell_stride, tl.int64)
    for sample in range(tl.program_id(1).to(index_type), tl.cast(num_samples, index_type), tl.num_programs(1)):
        tile = tl.program_id(0).to(tl.int64)
        cell_start, cols, groups, bias_start, bias_groups, bias_group_stride, bias_head_stride = _sample(
            sample_table_ptr, sample, aligned
        )
        sample_grad = grad_bias_ptr
        if grad_alignment > 1:
            sample_grad = _bias_base(grad_bias_ptr, sample_table_ptr, sample, grad_alignment)
        query_blocks = tl.cdiv(cols, block_query)
        key_blocks = tl.cdiv(cols, block_key)
        if include_full_bias:
            tiles_end = bias_groups * num_heads * query_blocks * key_blocks
        else:
            tiles_end = tl.where(bias_groups == 1, num_heads * query_blocks * key_blocks, 0)

        while tile < tiles_end:
            local = tile
            key_block = local % key_blocks
            local = local // key_blocks
            query_block = local % query_blocks
            if query_group_size > 1:
                # Reuse K/V across neighboring queries and Q/upstream across neighboring keys.
                query_block, key_block = tl.swizzle2d(
                    query_block, key_block, query_blocks, key_blocks, query_group_size
                )
            local = local // query_blocks
            head = local % num_heads
            bias_group_idx = local // num_heads
            if include_full_bias:
                bias_group = bias_group_idx
                first_group = tl.where(bias_groups == 1, 0, bias_group)
                group_count = tl.where(bias_groups == 1, groups, 1)
            else:
                bias_group = 0
                first_group, group_count = 0, groups
            _shared_bias_tile(
                query_ptr,
                key_ptr,
                value_ptr,
                mask_ptr,
                bias_ptr,
                lse_ptr,
                delta_ptr,
                upstream_ptr,
                sample_grad,
                sample,
                cell_start,
                cols,
                groups,
                bias_start,
                bias_group,
                bias_group_stride,
                bias_head_stride,
                first_group,
                group_count,
                cell_stride,
                head,
                query_block,
                key_block,
                num_heads,
                scale,
                head_size,
                has_mask,
                bias_layout,
                qkv_transposed,
                upstream_transposed,
                mask_layout,
                even,
                grad_alignment,
                block_query,
                block_key,
                block_channel,
                input_precision,
                short_live,
                group_stages,
                wide_indices,
            )
            tile += tl.num_programs(0)


@triton.jit
def _reduce_broadcast_axes(
    src_ptr,
    dst_ptr,
    out_elements,
    reduce_elements,
    k_ext0,
    k_str0,
    k_ext1,
    k_str1,
    k_ext2,
    k_str2,
    k_ext3,
    k_str3,
    r_ext0,
    r_str0,
    r_ext1,
    r_str1,
    r_ext2,
    r_str2,
    r_ext3,
    r_str3,
    EXTRA_KEPT: tl.constexpr,
    EXTRA_RED: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
) -> None:
    out_idx = tl.program_id(0).to(tl.int64) * BLOCK_OUT + tl.arange(0, BLOCK_OUT).to(tl.int64)
    out_mask = out_idx < out_elements
    rem = out_idx
    base_offset = tl.zeros((BLOCK_OUT,), dtype=tl.int64)
    for axis in tl.static_range(len(EXTRA_KEPT) - 1, -1, -1):
        ext = EXTRA_KEPT[axis][0]
        stride = EXTRA_KEPT[axis][1]
        coord = rem % ext
        rem = rem // ext
        base_offset += coord * stride
    c3 = rem % k_ext3
    rem = rem // k_ext3
    base_offset += c3 * k_str3
    c2 = rem % k_ext2
    rem = rem // k_ext2
    base_offset += c2 * k_str2
    c1 = rem % k_ext1
    rem = rem // k_ext1
    base_offset += c1 * k_str1
    base_offset += rem * k_str0

    acc = tl.zeros((BLOCK_OUT,), dtype=tl.float32)
    for r_idx in range(0, reduce_elements):
        r_rem = tl.cast(r_idx, tl.int64)
        r_off = tl.cast(0, tl.int64)
        for r_axis in tl.static_range(len(EXTRA_RED) - 1, -1, -1):
            r_ext = EXTRA_RED[r_axis][0]
            r_str = EXTRA_RED[r_axis][1]
            r_coord = r_rem % r_ext
            r_rem = r_rem // r_ext
            r_off += r_coord * r_str
        rc3 = r_rem % r_ext3
        r_rem = r_rem // r_ext3
        r_off += rc3 * r_str3
        rc2 = r_rem % r_ext2
        r_rem = r_rem // r_ext2
        r_off += rc2 * r_str2
        rc1 = r_rem % r_ext1
        r_rem = r_rem // r_ext1
        r_off += rc1 * r_str1
        r_off += r_rem * r_str0
        acc += tl.load(src_ptr + base_offset + r_off, mask=out_mask, other=0.0).to(tl.float32)

    tl.store(dst_ptr + out_idx, acc, mask=out_mask)
