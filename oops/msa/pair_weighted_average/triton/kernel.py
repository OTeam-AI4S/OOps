# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from oops.core.triton import add_rn, paged_program_id, round_tf32, row_offset

SEGMENT_FIELDS = 15
_SEGMENT_FIELDS = tl.constexpr(SEGMENT_FIELDS)
WEIGHTS_END = tl.constexpr(11)
PROJECTION_END = tl.constexpr(12)
AVERAGE_END = tl.constexpr(13)
PROBABILITY_END = tl.constexpr(14)


@triton.jit
def segment_tile(table, count, tile, column: tl.constexpr):
    # Each trailing column contains the exclusive tile ends for one phase.
    low = tl.full((), 0, tl.int64)
    high = tl.cast(count, tl.int64) - 1
    while low < high:
        middle = (low + high) // 2
        right = tile >= tl.load(table + middle * _SEGMENT_FIELDS + column)
        low = tl.where(right, middle + 1, low)
        high = tl.where(right, high, middle)
    record = table + low * _SEGMENT_FIELDS
    previous = tl.load(record - _SEGMENT_FIELDS + column, low > 0, other=0)
    return record, tile - previous


@triton.jit
def segment_rows(
    table, count, tile, column: tl.constexpr, block_rows: tl.constexpr, block_seqs: tl.constexpr, degree: tl.constexpr
):
    record, local = segment_tile(table, count, tile, column)
    tokens, depth = tl.load(record), tl.load(record + 1)
    block_tokens: tl.constexpr = block_rows // block_seqs
    lanes = tl.arange(0, block_rows)
    if block_tokens == 1:
        seq_tiles = tl.cdiv(depth, block_seqs)
        seq = local % seq_tiles * block_seqs + lanes
        token = local // seq_tiles + lanes * 0
    else:
        token_tiles = tl.cdiv(tokens, block_tokens)
        seq = local // token_tiles * block_seqs + lanes % block_seqs
        token = local % token_tiles * block_tokens + lanes // block_seqs
    row = tl.load(record + 2) + seq * tl.load(record + 3) + token * tl.load(record + 4)
    pitch = tl.load(record + 10)
    keyed = tl.load(record + 8) + token * pitch + seq * degree
    # Value pitches round to a power-of-two alignment. All head bases
    # therefore retain the alignment of a single head's features.
    alignment: tl.constexpr = degree & -degree
    return (
        row,
        tl.multiple_of(keyed, alignment),
        tl.multiple_of(tokens * pitch, alignment),
        (seq < depth) & (token < tokens),
    )


@triton.jit
def _batch_offset(batch, shape: tl.constexpr, strides: tl.constexpr):
    offset = tl.full(batch.shape, 0, tl.int64)
    for index in tl.static_range(len(shape) - 1, -1, -1):
        offset += batch % shape[index] * strides[index]
        batch //= shape[index]
    return offset


@triton.jit
def _weights_rows(tile, logical_rows, tokens, head_blocks, block_rows: tl.constexpr, block_heads: tl.constexpr):
    work = tile * block_rows + tl.arange(0, block_rows).to(tl.int64)
    row = work % tokens
    batch = work // tokens // head_blocks
    heads = (work // tokens % head_blocks)[:, None] * block_heads + tl.arange(0, block_heads)[None, :]
    return batch, row, heads, work < logical_rows


@triton.jit
def _softmax_cells(keys, heads, rows_live, tokens, num_heads):
    cell = rows_live[:, None] & (keys[None, :] < tokens)
    return cell[:, :, None] & (heads[:, None, :] < num_heads), cell


@triton.jit
def _masked_logits(
    logits, mask, mask_value, additive_mask: tl.constexpr, mask_in_projection_dtype: tl.constexpr, dtype: tl.constexpr
):
    if mask_in_projection_dtype:
        mask_value = mask_value.to(dtype).to(tl.float32)
    if additive_mask:
        masked = logits + mask_value
        if mask_in_projection_dtype:
            masked = masked.to(dtype).to(tl.float32)
    else:
        masked = mask_value
    return tl.where(mask != 0, logits, masked)


@triton.jit
def _load_masked_logits(
    logits_ptr,
    mask_ptr,
    logits_row,
    mask_row,
    keys,
    heads,
    active,
    cell,
    logits_j_stride,
    logits_h_stride,
    mask_j_stride,
    mask_kind: tl.constexpr,
    mask_value,
    additive_mask: tl.constexpr,
    mask_in_projection_dtype: tl.constexpr,
):
    offsets = logits_row[:, None, None] + keys[None, :, None] * logits_j_stride
    logits = tl.load(logits_ptr + offsets + heads[:, None, :] * logits_h_stride, active, -float("inf")).to(tl.float32)
    if mask_kind:
        mask = tl.load(mask_ptr + mask_row[:, None] + keys[None, :] * mask_j_stride, cell, 0)
        logits = _masked_logits(
            logits, mask[:, :, None], mask_value, additive_mask, mask_in_projection_dtype, logits_ptr.dtype.element_ty
        )
    return tl.where(active, logits, -float("inf"))


@triton.jit
def _segment_weights(
    table,
    count,
    tile,
    head_blocks,
    pair_stride,
    mask_stride,
    pair_transposed: tl.constexpr,
    mask_transposed: tl.constexpr,
    block_rows: tl.constexpr,
    block_heads: tl.constexpr,
):
    record, local = segment_tile(table, count, tile, WEIGHTS_END)
    tokens, pitch = tl.load(record), tl.load(record + 9)
    _, row, heads, live = _weights_rows(local, tokens * head_blocks, tokens, head_blocks, block_rows, block_heads)
    logits = tl.load(record + 5) + row * (pair_stride if pair_transposed else pair_stride * tokens)
    mask = tl.load(record + 6) + row * (mask_stride if mask_transposed else mask_stride * tokens)
    base = (tl.load(record + 7) + row * pitch)[:, None] + heads * (tokens * pitch)
    logits_key = pair_stride * tokens if pair_transposed else pair_stride
    mask_key = mask_stride * tokens if mask_transposed else mask_stride
    return tokens, pitch, heads, live, logits, mask, base, logits_key, mask_key


@triton.jit
def _weighted_average_weights(
    logits_ptr,
    mask_ptr,
    weights_ptr,
    prefix: tl.constexpr,
    logits_prefix_strides: tl.constexpr,
    logits_i_stride,
    pair_stride,
    logits_h_stride,
    mask_prefix_strides: tl.constexpr,
    mask_i_stride,
    mask_stride,
    weights_b_stride,
    weights_h_stride,
    weights_i_stride,
    weights_j_stride,
    extent,
    storage_extent,
    num_heads,
    logical_rows,
    head_blocks,
    padded: tl.constexpr,
    mask_kind: tl.constexpr,
    mask_value,
    additive_mask: tl.constexpr,
    mask_in_projection_dtype: tl.constexpr,
    block_rows: tl.constexpr,
    block_keys: tl.constexpr,
    block_heads: tl.constexpr,
    table=None,
    count=None,
    pair_transposed: tl.constexpr = False,
    mask_transposed: tl.constexpr = False,
):
    tiles = tl.cdiv(tl.cast(logical_rows, tl.int64), block_rows)
    lanes = tl.arange(0, block_keys).to(tl.int64)
    for tile in range(tl.program_id(0).to(tl.int64), tiles, tl.num_programs(0).to(tl.int64)):
        if table is not None:
            tokens, storage_tokens, heads, live, logits_row, mask_row, base, logits_j_stride, mask_j_stride = (
                _segment_weights(
                    table,
                    count,
                    tile,
                    head_blocks,
                    pair_stride,
                    mask_stride,
                    pair_transposed,
                    mask_transposed,
                    block_rows,
                    block_heads,
                )
            )
            valid_rows = live
        else:
            tokens, storage_tokens = extent, storage_extent
            logits_j_stride, mask_j_stride = pair_stride, mask_stride
            batch, row, heads, live = _weights_rows(
                tile, logical_rows, storage_tokens, head_blocks, block_rows, block_heads
            )
            valid_rows = live & (row < tokens) if padded else live
            logits_row = _batch_offset(batch, prefix, logits_prefix_strides) + row * logits_i_stride
            mask_row = (
                _batch_offset(batch, prefix, mask_prefix_strides) + row * mask_i_stride if mask_kind else batch * 0
            )
            base = (batch * weights_b_stride + row * weights_i_stride)[:, None] + heads * weights_h_stride
        maximum = tl.full((block_rows, block_heads), -float("inf"), tl.float32)
        normalizer = tl.zeros((block_rows, block_heads), tl.float32)
        for start in range(0, tl.cast(tokens, tl.int64), block_keys):
            keys = start + lanes
            active, cell = _softmax_cells(keys, heads, valid_rows, tokens, num_heads)
            logits = _load_masked_logits(
                logits_ptr,
                mask_ptr,
                logits_row,
                mask_row,
                keys,
                heads,
                active,
                cell,
                logits_j_stride,
                logits_h_stride,
                mask_j_stride,
                mask_kind,
                mask_value,
                additive_mask,
                mask_in_projection_dtype,
            )
            block_max = tl.maximum(maximum, tl.max(logits, 1))
            safe = tl.where(block_max == -float("inf"), 0.0, block_max)
            shifted = tl.exp(logits - safe[:, None, :])
            rescale = tl.where(maximum == -float("inf"), 0.0, tl.exp(maximum - safe))
            normalizer = normalizer * rescale + tl.sum(shifted, 1)
            maximum = block_max
        safe = tl.where(maximum == -float("inf"), 0.0, maximum)
        for start in range(0, tl.cast(storage_tokens, tl.int64), block_keys):
            keys = start + lanes
            active, cell = _softmax_cells(keys, heads, valid_rows, tokens, num_heads)
            logits = _load_masked_logits(
                logits_ptr,
                mask_ptr,
                logits_row,
                mask_row,
                keys,
                heads,
                active,
                cell,
                logits_j_stride,
                logits_h_stride,
                mask_j_stride,
                mask_kind,
                mask_value,
                additive_mask,
                mask_in_projection_dtype,
            )
            probability = tl.exp(logits - safe[:, None, :]) / normalizer[:, None, :]
            store = active
            if padded:
                # Backward can cast the full FP32 probability buffer before slicing it for the contraction.
                probability = tl.where(active, probability, 0.0)
                store, _ = _softmax_cells(keys, heads, live, storage_tokens, num_heads)
            tl.store(weights_ptr + base[:, None, :] + keys[None, :, None] * weights_j_stride, probability, store)


@triton.jit
def _weighted_average_softmax_backward(
    probabilities_ptr,
    upstream_ptr,
    output_ptr,
    mask_ptr,
    probability_batch_stride,
    probability_head_stride,
    probability_row_stride,
    probability_key_stride,
    upstream_batch_stride,
    upstream_head_stride,
    upstream_row_stride,
    upstream_key_stride,
    output_row_stride,
    pair_stride,
    prefix: tl.constexpr,
    mask_prefix_strides: tl.constexpr,
    mask_row_stride,
    mask_stride,
    extent,
    num_heads,
    logical_rows,
    head_blocks,
    has_mask: tl.constexpr,
    block_rows: tl.constexpr,
    block_keys: tl.constexpr,
    block_heads: tl.constexpr,
    table=None,
    count=None,
    pair_transposed: tl.constexpr = False,
    mask_transposed: tl.constexpr = False,
):
    tiles = tl.cdiv(tl.cast(logical_rows, tl.int64), block_rows)
    lanes = tl.arange(0, block_keys).to(tl.int64)
    for tile in range(tl.program_id(0).to(tl.int64), tiles, tl.num_programs(0).to(tl.int64)):
        if table is not None:
            tokens, _pitch, heads, live, logits_row, mask_row, probability_base, output_key_stride, mask_key_stride = (
                _segment_weights(
                    table,
                    count,
                    tile,
                    head_blocks,
                    pair_stride,
                    mask_stride,
                    pair_transposed,
                    mask_transposed,
                    block_rows,
                    block_heads,
                )
            )
            upstream_base = probability_base
            output_base = logits_row[:, None] + heads
        else:
            tokens, output_key_stride, mask_key_stride = extent, pair_stride, mask_stride
            batch, row, heads, live = _weights_rows(tile, logical_rows, tokens, head_blocks, block_rows, block_heads)
            mask_row = (
                _batch_offset(batch, prefix, mask_prefix_strides) + row * mask_row_stride if has_mask else batch * 0
            )
            probability_base = (batch * probability_batch_stride + row * probability_row_stride)[:, None]
            probability_base += heads * probability_head_stride
            upstream_base = (batch * upstream_batch_stride + row * upstream_row_stride)[:, None]
            upstream_base += heads * upstream_head_stride
            output_base = ((batch * tokens) * tokens * num_heads + row * output_row_stride)[:, None] + heads
        total = tl.zeros((block_rows, block_heads), tl.float32)
        for start in range(0, tl.cast(tokens, tl.int64), block_keys):
            keys = start + lanes
            active, _ = _softmax_cells(keys, heads, live, tokens, num_heads)
            probability = tl.load(
                probabilities_ptr + probability_base[:, None, :] + keys[None, :, None] * probability_key_stride,
                active,
                0,
            ).to(tl.float32)
            upstream = tl.load(
                upstream_ptr + upstream_base[:, None, :] + keys[None, :, None] * upstream_key_stride, active, 0
            ).to(tl.float32)
            total += tl.sum(probability * upstream, 1)
        for start in range(0, tl.cast(tokens, tl.int64), block_keys):
            keys = start + lanes
            active, cell = _softmax_cells(keys, heads, live, tokens, num_heads)
            probability = tl.load(
                probabilities_ptr + probability_base[:, None, :] + keys[None, :, None] * probability_key_stride,
                active,
                0,
            ).to(tl.float32)
            upstream = tl.load(
                upstream_ptr + upstream_base[:, None, :] + keys[None, :, None] * upstream_key_stride, active, 0
            ).to(tl.float32)
            value = probability * (upstream - total[:, None, :])
            if has_mask:
                keep = tl.load(mask_ptr + mask_row[:, None] + keys[None, :] * mask_key_stride, cell, 0) != 0
                value = tl.where(keep[:, :, None], value, 0.0)
            offsets = output_base[:, None, :] + keys[None, :, None] * output_key_stride
            tl.store(output_ptr + offsets, value, active)


_PROJECTION_GEOMETRY = (
    "average_shape",
    "average_strides",
    "output_shape",
    "output_strides",
    "average_seqs",
    "average_tokens",
    "average_groups",
    "average_seq_stride",
    "average_token_stride",
    "average_head_stride",
)


@triton.jit(do_not_specialize=_PROJECTION_GEOMETRY, do_not_specialize_on_alignment=_PROJECTION_GEOMETRY)
def _project_rows(
    rows_ptr,
    weight_ptr,
    output_ptr,
    average_ptr,
    rows,
    channels: tl.constexpr,
    width: tl.constexpr,
    weight_stride_width,
    weight_stride_channel,
    block_rows: tl.constexpr,
    block_width: tl.constexpr,
    block_channels: tl.constexpr,
    input_precision: tl.constexpr,
    apply_gate: tl.constexpr,
    average_seqs,
    average_tokens,
    average_groups,
    average_shape,
    average_strides,
    average_seq_stride,
    average_token_stride,
    average_head_stride,
    average_schedule: tl.constexpr,
    block_seqs: tl.constexpr,
    average_degree: tl.constexpr,
    average_feature_stride: tl.constexpr,
    output_keyed: tl.constexpr,
    output_shape,
    output_strides,
    table=None,
):
    if table is not None:
        row_tiles = tl.cast(rows, tl.int64)
    elif average_schedule:
        block_tokens: tl.constexpr = block_rows // block_seqs
        token_tiles = tl.cdiv(tl.cast(average_tokens, tl.int64), block_tokens)
        if average_schedule == 1:
            row_tiles = token_tiles
        else:
            seq_tiles = tl.cdiv(tl.cast(average_seqs, tl.int64), block_seqs)
            row_tiles = token_tiles * seq_tiles * average_groups
    else:
        row_tiles = tl.cdiv(tl.cast(rows, tl.int64), block_rows)
    width_tiles = tl.cdiv(width, block_width)
    reduction_tiles: tl.constexpr = tl.cdiv(channels, block_channels)
    for tile in range(tl.program_id(0).to(tl.int64), row_tiles * width_tiles, tl.num_programs(0).to(tl.int64)):
        lane_rows = tl.arange(0, block_rows)
        m_tile = tile // width_tiles
        if table is not None:
            m, keyed, head_stride, active_row = segment_rows(
                table, average_groups, m_tile, PROJECTION_END, block_rows, block_seqs, average_degree
            )
        elif average_schedule:
            if average_schedule == 1:
                tile_token = m_tile
                tile_seq = tl.program_id(1).to(tl.int64)
                group = tl.program_id(2).to(tl.int64)
            else:
                tile_token = m_tile % token_tiles
                tile_seq = m_tile // token_tiles % seq_tiles
                group = m_tile // (token_tiles * seq_tiles)
            seq = tile_seq * block_seqs + lane_rows % block_seqs
            token = tile_token * block_tokens + lane_rows // block_seqs
            m = (group * average_seqs + seq) * average_tokens + token
            active_row = (seq < average_seqs) & (token < average_tokens)
        else:
            m = m_tile * block_rows + lane_rows
            active_row = m < rows
        n = (tile % width_tiles) * block_width + tl.arange(0, block_width)
        k_lanes = tl.arange(0, block_channels).to(tl.int64)
        logits = tl.zeros((block_rows, block_width), dtype=tl.float32)
        for start in range(0, reduction_tiles):
            k = tl.cast(start, tl.int64) * block_channels + k_lanes
            left = tl.load(
                rows_ptr + m[:, None] * channels + k[None, :],
                active_row[:, None] & (k[None, :] < channels),
                0,
            )
            right = tl.load(
                weight_ptr + n[None, :] * weight_stride_width + k[:, None] * weight_stride_channel,
                (n[None, :] < width) & (k[:, None] < channels),
                0,
            )
            if input_precision == "tf32":
                left = round_tf32(left)
                right = round_tf32(right)
            logits = add_rn(logits, tl.dot(left, right, input_precision=input_precision))
        offsets = m[:, None] * width + n[None, :]
        active = active_row[:, None] & (n[None, :] < width)
        if table is not None:
            average_offsets = keyed[:, None] + (n // average_degree * head_stride + n % average_degree)[None, :]
        elif average_schedule:
            base = row_offset(tl.full((), 0, tl.int64) + group, average_shape, average_strides)
            row_offsets = base + seq * average_seq_stride + token * average_token_stride
            column_offsets = n // average_degree * average_head_stride + n % average_degree * average_feature_stride
            average_offsets = row_offsets[:, None] + column_offsets[None, :]
        else:
            average_offsets = offsets
        if output_keyed:
            offsets = average_offsets
        if apply_gate:
            average = tl.load(average_ptr + average_offsets, active, other=0).to(tl.float32)
            logits = tl.sigmoid(logits) * average
        if len(output_shape):
            row_offsets = row_offset(m, output_shape[:-1], output_strides[:-1])
            offsets = row_offsets[:, None] + n[None, :] * output_strides[-1]
        tl.store(output_ptr + offsets, logits, active)


@triton.jit
def _sparse_gate_forward(
    averaged_ptr,
    gate_logits_ptr,
    output_ptr,
    elements,
    wide: tl.constexpr,
    block: tl.constexpr,
    program_start=None,
) -> None:
    tile = paged_program_id(program_start)
    offsets = tile * block + tl.arange(0, block).to(tl.int64)
    active = offsets < elements
    work_ty: tl.constexpr = tl.float64 if wide else tl.float32
    proj_ty: tl.constexpr = output_ptr.dtype.element_ty
    logits = tl.load(gate_logits_ptr + offsets, mask=active, other=0.0).to(work_ty)
    if wide:
        sig = 1.0 / (1.0 + libdevice.exp(-logits))
    else:
        sig = tl.div_rn(1.0, 1.0 + libdevice.exp(-logits)).to(proj_ty).to(work_ty)
    averaged = tl.load(averaged_ptr + offsets, mask=active, other=0.0).to(work_ty)
    tl.store(output_ptr + offsets, (averaged * sig).to(proj_ty), mask=active)


@triton.jit
def _sparse_gate_backward(
    gate_logits_ptr,
    averaged_ptr,
    upstream_ptr,
    gated_ptr,
    d_gate_ptr,
    d_avg_ptr,
    elements,
    wide: tl.constexpr,
    need_gated: tl.constexpr,
    need_d_gate: tl.constexpr,
    need_d_avg: tl.constexpr,
    block: tl.constexpr,
    program_start=None,
) -> None:
    tile = paged_program_id(program_start)
    offsets = tile * block + tl.arange(0, block).to(tl.int64)
    active = offsets < elements
    work_ty: tl.constexpr = tl.float64 if wide else tl.float32
    proj_ty: tl.constexpr = gate_logits_ptr.dtype.element_ty
    logits = tl.load(gate_logits_ptr + offsets, mask=active, other=0.0).to(work_ty)
    if wide:
        sig = 1.0 / (1.0 + libdevice.exp(-logits))
    else:
        sig = tl.div_rn(1.0, 1.0 + libdevice.exp(-logits)).to(proj_ty).to(work_ty)
    if need_gated or need_d_gate:
        averaged = tl.load(averaged_ptr + offsets, mask=active, other=0.0).to(work_ty)
    if need_d_gate or need_d_avg:
        upstream = tl.load(upstream_ptr + offsets, mask=active, other=0.0).to(work_ty)
    if need_gated:
        tl.store(gated_ptr + offsets, (averaged * sig).to(proj_ty), mask=active)
    if need_d_gate:
        product = (upstream * averaged).to(proj_ty).to(work_ty)
        d_gate = (product * sig) * (1.0 - sig)
        tl.store(d_gate_ptr + offsets, d_gate.to(proj_ty), mask=active)
    if need_d_avg:
        tl.store(d_avg_ptr + offsets, (upstream * sig).to(proj_ty), mask=active)
