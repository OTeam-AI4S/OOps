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

from oops.core.triton import add_rn, paged_program_id, round_tf32, row_offset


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
def _weighted_average_weights(
    logits_ptr,
    mask_ptr,
    weights_ptr,
    prefix: tl.constexpr,
    logits_prefix_strides: tl.constexpr,
    logits_i_stride,
    logits_j_stride,
    logits_h_stride,
    mask_prefix_strides: tl.constexpr,
    mask_i_stride,
    mask_j_stride,
    weights_b_stride,
    weights_h_stride,
    weights_i_stride,
    weights_j_stride,
    tokens,
    storage_tokens,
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
):
    tiles = tl.cdiv(tl.cast(logical_rows, tl.int64), block_rows)
    lanes = tl.arange(0, block_keys).to(tl.int64)
    for tile in range(tl.program_id(0).to(tl.int64), tiles, tl.num_programs(0).to(tl.int64)):
        batch, row, heads, live = _weights_rows(
            tile, logical_rows, storage_tokens, head_blocks, block_rows, block_heads
        )
        valid_rows = live & (row < tokens) if padded else live
        logits_row = _batch_offset(batch, prefix, logits_prefix_strides) + row * logits_i_stride
        mask_row = _batch_offset(batch, prefix, mask_prefix_strides) + row * mask_i_stride if mask_kind else batch * 0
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
                # The contraction reads the full aligned plane.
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
    output_key_stride,
    prefix: tl.constexpr,
    mask_prefix_strides: tl.constexpr,
    mask_row_stride,
    mask_key_stride,
    tokens,
    num_heads,
    logical_rows,
    head_blocks,
    has_mask: tl.constexpr,
    block_rows: tl.constexpr,
    block_keys: tl.constexpr,
    block_heads: tl.constexpr,
):
    tiles = tl.cdiv(tl.cast(logical_rows, tl.int64), block_rows)
    lanes = tl.arange(0, block_keys).to(tl.int64)
    for tile in range(tl.program_id(0).to(tl.int64), tiles, tl.num_programs(0).to(tl.int64)):
        batch, row, heads, live = _weights_rows(tile, logical_rows, tokens, head_blocks, block_rows, block_heads)
        mask_row = _batch_offset(batch, prefix, mask_prefix_strides) + row * mask_row_stride if has_mask else batch * 0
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


@triton.jit
def _segmented_pair_weighted_average_softmax(
    logits_ptr,
    mask_ptr,
    weights_ptr,
    pair_row_offsets_ptr,
    pair_cell_offsets_ptr,
    num_samples,
    num_heads,
    num_programs: tl.constexpr,
    mask_kind: tl.constexpr,
    mask_value,
    additive_mask: tl.constexpr,
    mask_in_projection_dtype: tl.constexpr,
    block_query: tl.constexpr,
    block_key: tl.constexpr,
    static_groups: tl.constexpr,
    mask_cell_stride: tl.constexpr,
    mask_prefix: tl.constexpr,
    mask_prefix_strides: tl.constexpr,
) -> None:
    tile_index = tl.program_id(0).to(tl.int64)
    last_problem_end = tile_index * 0
    query_lanes = tl.arange(0, block_query).to(tl.int64)
    key_lanes = tl.arange(0, block_key).to(tl.int64)

    for sample_index in range(0, num_samples):
        sample = sample_index
        row_start = tl.load(pair_row_offsets_ptr + sample).to(tl.int64)
        row_end = tl.load(pair_row_offsets_ptr + sample + 1).to(tl.int64)
        size = row_end - row_start
        cell_start = tl.load(pair_cell_offsets_ptr + sample).to(tl.int64)
        if mask_kind == 1:
            biological_sample = sample - sample % static_groups
            mask_start = tl.load(pair_cell_offsets_ptr + biological_sample).to(tl.int64) // static_groups
            mask_group = _batch_offset(sample % static_groups, mask_prefix, mask_prefix_strides)
        query_blocks = tl.cdiv(size, block_query)
        problem_end = last_problem_end + query_blocks * num_heads

        while tile_index >= last_problem_end and tile_index < problem_end:
            local_tile = tile_index - last_problem_end
            query_block = local_tile % query_blocks
            head = local_tile // query_blocks
            queries = query_block * block_query + query_lanes
            query_mask = queries < size
            row_max = tl.full((block_query,), -float("inf"), tl.float32)
            normalizer = tl.zeros((block_query,), tl.float32)

            for key_start in range(0, size, block_key):
                keys = key_start + key_lanes
                key_mask = keys < size
                cells = cell_start + queries[:, None] * size + keys[None, :]
                logits = tl.load(
                    logits_ptr + cells * num_heads + head,
                    mask=query_mask[:, None] & key_mask[None, :],
                    other=-float("inf"),
                ).to(tl.float32)
                if mask_kind == 1:
                    keep = tl.load(
                        mask_ptr
                        + (mask_start + queries[:, None] * size + keys[None, :]) * mask_cell_stride
                        + mask_group,
                        mask=query_mask[:, None] & key_mask[None, :],
                        other=0,
                    )
                    logits = _masked_logits(
                        logits, keep, mask_value, additive_mask, mask_in_projection_dtype, logits_ptr.dtype.element_ty
                    )
                    logits = tl.where(query_mask[:, None] & key_mask[None, :], logits, -float("inf"))
                block_max = tl.maximum(row_max, tl.max(logits, axis=1))
                safe_max = tl.where(block_max == -float("inf"), 0.0, block_max)
                rescale = tl.where(row_max == -float("inf"), 0.0, tl.exp(row_max - safe_max))
                normalizer = normalizer * rescale + tl.sum(tl.exp(logits - safe_max[:, None]), axis=1)
                row_max = block_max

            safe_max = tl.where(row_max == -float("inf"), 0.0, row_max)
            for key_start in range(0, size, block_key):
                keys = key_start + key_lanes
                key_mask = keys < size
                cells = cell_start + queries[:, None] * size + keys[None, :]
                logits = tl.load(
                    logits_ptr + cells * num_heads + head,
                    mask=query_mask[:, None] & key_mask[None, :],
                    other=-float("inf"),
                ).to(tl.float32)
                if mask_kind == 1:
                    keep = tl.load(
                        mask_ptr
                        + (mask_start + queries[:, None] * size + keys[None, :]) * mask_cell_stride
                        + mask_group,
                        mask=query_mask[:, None] & key_mask[None, :],
                        other=0,
                    )
                    logits = _masked_logits(
                        logits, keep, mask_value, additive_mask, mask_in_projection_dtype, logits_ptr.dtype.element_ty
                    )
                    logits = tl.where(query_mask[:, None] & key_mask[None, :], logits, -float("inf"))
                probabilities = tl.exp(logits - safe_max[:, None]) / normalizer[:, None]
                tl.store(
                    weights_ptr + cells * num_heads + head,
                    probabilities,
                    mask=query_mask[:, None] & key_mask[None, :],
                )
            tile_index += num_programs

        last_problem_end = problem_end


@triton.jit
def _segmented_pair_weighted_average_softmax_backward(
    weights_ptr,
    upstream_ptr,
    mask_ptr,
    grad_logits_ptr,
    pair_row_offsets_ptr,
    pair_cell_offsets_ptr,
    num_samples,
    num_heads,
    num_programs: tl.constexpr,
    mask_kind: tl.constexpr,
    block_query: tl.constexpr,
    block_key: tl.constexpr,
    static_groups: tl.constexpr,
    mask_cell_stride: tl.constexpr,
    mask_prefix: tl.constexpr,
    mask_prefix_strides: tl.constexpr,
) -> None:
    tile_index = tl.program_id(0).to(tl.int64)
    last_problem_end = tile_index * 0
    query_lanes = tl.arange(0, block_query).to(tl.int64)
    key_lanes = tl.arange(0, block_key).to(tl.int64)

    for sample_index in range(0, num_samples):
        sample = sample_index
        row_start = tl.load(pair_row_offsets_ptr + sample).to(tl.int64)
        row_end = tl.load(pair_row_offsets_ptr + sample + 1).to(tl.int64)
        size = row_end - row_start
        cell_start = tl.load(pair_cell_offsets_ptr + sample).to(tl.int64)
        if mask_kind == 1:
            biological_sample = sample - sample % static_groups
            mask_start = tl.load(pair_cell_offsets_ptr + biological_sample).to(tl.int64) // static_groups
            mask_group = _batch_offset(sample % static_groups, mask_prefix, mask_prefix_strides)
        query_blocks = tl.cdiv(size, block_query)
        problem_end = last_problem_end + query_blocks * num_heads

        while tile_index >= last_problem_end and tile_index < problem_end:
            local_tile = tile_index - last_problem_end
            query_block = local_tile % query_blocks
            head = local_tile // query_blocks
            queries = query_block * block_query + query_lanes
            query_mask = queries < size
            delta = tl.zeros((block_query,), tl.float32)

            for key_start in range(0, size, block_key):
                keys = key_start + key_lanes
                key_mask = keys < size
                cells = cell_start + queries[:, None] * size + keys[None, :]
                probabilities = tl.load(
                    weights_ptr + cells * num_heads + head,
                    mask=query_mask[:, None] & key_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                upstream = tl.load(
                    upstream_ptr + cells * num_heads + head,
                    mask=query_mask[:, None] & key_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                delta += tl.sum(probabilities * upstream, axis=1)

            for key_start in range(0, size, block_key):
                keys = key_start + key_lanes
                key_mask = keys < size
                cells = cell_start + queries[:, None] * size + keys[None, :]
                probabilities = tl.load(
                    weights_ptr + cells * num_heads + head,
                    mask=query_mask[:, None] & key_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                upstream = tl.load(
                    upstream_ptr + cells * num_heads + head,
                    mask=query_mask[:, None] & key_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                gradient = probabilities * (upstream - delta[:, None])
                if mask_kind == 1:
                    keep = tl.load(
                        mask_ptr
                        + (mask_start + queries[:, None] * size + keys[None, :]) * mask_cell_stride
                        + mask_group,
                        mask=query_mask[:, None] & key_mask[None, :],
                        other=0,
                    )
                    gradient = tl.where(keep != 0, gradient, 0.0)
                tl.store(
                    grad_logits_ptr + cells * num_heads + head,
                    gradient,
                    mask=query_mask[:, None] & key_mask[None, :],
                )
            tile_index += num_programs

        last_problem_end = problem_end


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
    "logical_tokens",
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
    logical_tokens,
    output_keyed: tl.constexpr,
    output_shape,
    output_strides,
):
    if average_schedule:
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
        if average_schedule:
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
            input_tokens = logical_tokens if output_keyed else average_tokens
            m = (group * average_seqs + seq) * input_tokens + token
            active_row = (seq < average_seqs) & (token < input_tokens)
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
        if average_schedule:
            base = row_offset(tl.full((), 0, tl.int64) + group, average_shape, average_strides)
            row_offsets = base + seq * average_seq_stride + token * average_token_stride
            column_offsets = n // average_degree * average_head_stride + n % average_degree * average_feature_stride
            average_offsets = row_offsets[:, None] + column_offsets[None, :]
        else:
            average_offsets = offsets
        if output_keyed:
            offsets = average_offsets
            active = (seq[:, None] < average_seqs) & (token[:, None] < average_tokens) & (n[None, :] < width)
            logits = tl.where(token[:, None] < logical_tokens, logits, 0)
        if apply_gate:
            average = tl.load(average_ptr + average_offsets, active, other=0).to(tl.float32)
            logits = tl.sigmoid(logits) * average
        if len(output_shape):
            row_offsets = row_offset(m, output_shape[:-1], output_strides[:-1])
            offsets = row_offsets[:, None] + n[None, :] * output_strides[-1]
        tl.store(output_ptr + offsets, logits, active)


@triton.jit
def _strided_bmm(
    a_ptr,
    b_ptr,
    c_ptr,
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
    wide: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    input_precision: tl.constexpr,
    accumulate: tl.constexpr,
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

    m_offs = m_tile * block_m + tl.arange(0, block_m).to(tl.int64)
    n_offs = n_tile * block_n + tl.arange(0, block_n).to(tl.int64)
    m_mask = m_offs < M
    n_mask = n_offs < N

    a_batch = a_ptr + batch * a_stride_b
    b_batch = b_ptr + batch * b_stride_b
    acc_ty: tl.constexpr = tl.float64 if wide else tl.float32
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
        if wide:
            acc += tl.dot(lhs, rhs, input_precision="ieee", out_dtype=tl.float64)
        else:
            if input_precision == "tf32":
                lhs = round_tf32(lhs)
                rhs = round_tf32(rhs)
            acc = tl.dot(lhs, rhs, acc, input_precision=input_precision, out_dtype=tl.float32)

    c_offs = c_ptr + batch * c_stride_b + m_offs[:, None] * c_stride_m + n_offs[None, :] * c_stride_n
    out_mask = m_mask[:, None] & n_mask[None, :]
    if accumulate:
        prev = tl.load(c_offs, mask=out_mask, other=0.0).to(acc_ty)
        acc += prev
    tl.store(c_offs, acc, mask=out_mask)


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


@triton.jit
def _merge_rounded_normalized_gradient(gate_ptr, value_ptr, elements, block: tl.constexpr, program_start=None):
    tile = tl.program_id(0).to(tl.int64)
    if program_start is not None:
        tile += tl.cast(program_start, tl.int64)
    index = tile * block + tl.arange(0, block)
    active = index < elements
    gate = tl.load(gate_ptr + index, active, 0.0).to(value_ptr.dtype.element_ty).to(tl.float32)
    value = tl.load(value_ptr + index, active, 0.0).to(tl.float32)
    tl.store(value_ptr + index, gate + value, active)


@triton.jit(do_not_specialize=("seqs", "tokens", "pitch", "program_start"))
def _gate_output_products(
    gate_logits_ptr,
    averaged_ptr,
    upstream_ptr,
    grad_averaged_ptr,
    size,
    seqs,
    tokens,
    pitch,
    prefix,
    prefix_strides,
    tail_strides,
    heads: tl.constexpr,
    degree: tl.constexpr,
    block_rows: tl.constexpr,
    block_cols: tl.constexpr,
    need_grad_gate: tl.constexpr,
    need_grad_averaged: tl.constexpr,
    need_gated: tl.constexpr,
    block_size: tl.constexpr,
    program_start=None,
) -> None:
    tile = tl.program_id(0).to(tl.int64)
    if program_start is not None:
        tile += tl.cast(program_start, tl.int64)
    if block_rows:
        row_tiles = tl.cdiv(seqs, block_rows)
        column_tiles = tl.cdiv(tl.cast(pitch, tl.int64) * heads * degree, block_cols)
        seq = tile % row_tiles * block_rows + tl.arange(0, block_rows)
        col = (tile // row_tiles % column_tiles) * block_cols + tl.arange(0, block_cols)
        batch = tile // (row_tiles * column_tiles)
        feature = col % degree
        head = col // degree % heads
        token = col // (heads * degree)
        offsets = (batch * seqs + seq[:, None]) * (tl.cast(tokens, tl.int64) * heads * degree) + col[None, :]
        physical = (seq[:, None] < seqs) & (token[None, :] < pitch)
        active = physical & (token[None, :] < tokens)
        keyed_offsets = (
            row_offset(batch, prefix, prefix_strides)
            + seq[:, None] * tail_strides[0]
            + token[None, :] * tail_strides[1]
            + head[None, :] * tail_strides[2]
            + feature[None, :] * tail_strides[3]
        )
    else:
        offsets = tile * block_size + tl.arange(0, block_size)
        active = offsets < size
        physical = active
        keyed_offsets = offsets
    logits = tl.load(gate_logits_ptr + offsets, mask=active, other=0.0).to(tl.float32)
    gate = tl.div_rn(1.0, 1.0 + libdevice.exp(-logits))
    if need_grad_gate or need_gated:
        averaged = tl.load(averaged_ptr + offsets, mask=active, other=0.0).to(tl.float32)
    if need_grad_gate or need_grad_averaged:
        upstream = tl.load(upstream_ptr + offsets, mask=active, other=0.0).to(tl.float32)
    if need_grad_gate:
        product = upstream * averaged
        grad_gate = (product * gate) * (1.0 - gate)
        tl.store(gate_logits_ptr + offsets, grad_gate, mask=active)
    if need_grad_averaged:
        grad_averaged = upstream * gate
        if block_rows:
            grad_averaged = tl.where(active, grad_averaged, 0.0)
        tl.store(grad_averaged_ptr + keyed_offsets, grad_averaged, mask=physical)
    if need_gated:
        tl.store(averaged_ptr + offsets, gate * averaged, mask=active)


@triton.jit
def _packed_pair_weighted_average_layout(
    input_ptr,
    output_ptr,
    msa_outer_offsets_ptr,
    msa_packed_offsets_ptr,
    pair_row_offsets_ptr,
    row_start,
    rows,
    channels: tl.constexpr,
    input_row_stride: tl.constexpr,
    input_channel_stride: tl.constexpr,
    input_negative: tl.constexpr,
    samples: tl.constexpr,
    groups: tl.constexpr,
    msa_order: tl.constexpr,
    scatter: tl.constexpr,
    block_rows: tl.constexpr,
    block_channels: tl.constexpr,
):
    row_tiles = tl.cdiv(tl.cast(rows, tl.int64), block_rows)
    channel_tiles = tl.cdiv(tl.cast(channels, tl.int64), block_channels)
    for task in range(tl.program_id(0).to(tl.int64), row_tiles * channel_tiles, tl.num_programs(0).to(tl.int64)):
        local_row = (task % row_tiles) * block_rows + tl.arange(0, block_rows)
        row = row_start + local_row
        channel = (task // row_tiles) * block_channels + tl.arange(0, block_channels).to(tl.int64)
        lower = tl.full((block_rows,), 0, tl.int64)
        upper = tl.full((block_rows,), samples, tl.int64)
        while tl.sum((lower < upper).to(tl.int32), 0) > 0:
            midpoint = lower + (upper - lower) // 2
            boundary = tl.load(msa_packed_offsets_ptr + midpoint + 1, midpoint < samples, 0)
            right = row >= boundary
            active_search = lower < upper
            lower = tl.where(active_search & right, midpoint + 1, lower)
            upper = tl.where(active_search & ~right, midpoint, upper)
        active_row = (local_row < rows) & (lower < samples)
        begin = tl.load(msa_packed_offsets_ptr + lower, active_row, 0)
        depth = tl.load(msa_outer_offsets_ptr + lower + 1, active_row, 0) - tl.load(
            msa_outer_offsets_ptr + lower, active_row, 0
        )
        tokens = tl.load(pair_row_offsets_ptr + lower + 1, active_row, 0) - tl.load(
            pair_row_offsets_ptr + lower, active_row, 0
        )
        offset = row - begin
        sequence, token = offset // tl.maximum(tokens, 1), offset % tl.maximum(tokens, 1)
        group = lower % groups
        biological = lower - group
        biological_begin = tl.load(msa_packed_offsets_ptr + biological, active_row, 0) // groups
        if msa_order == "token":
            physical_row = (biological_begin + token * depth) * groups + group * depth + sequence
        elif msa_order == "transposed":
            end = tl.load(msa_packed_offsets_ptr + lower + 1, active_row, 0)
            depth = (end - begin) // tl.maximum(tokens, 1)
            physical_row = (biological_begin + token * depth + sequence) * groups + group
        elif msa_order == "depth":
            physical_row = (biological_begin + sequence * tokens) * groups + group * tokens + token
        else:
            physical_row = (biological_begin + offset) * groups + group
        active = active_row[:, None] & (channel[None, :] < channels)
        source_row = local_row if scatter else physical_row
        target_row = physical_row if scatter else local_row
        value = tl.load(
            input_ptr + source_row[:, None] * input_row_stride + channel[None, :] * input_channel_stride, active, 0
        )
        if input_negative:
            value = -value
        tl.store(output_ptr + target_row[:, None] * channels + channel[None, :], value, active)


@triton.jit
def _pair_weighted_average_expand_metadata(
    msa_outer_ptr,
    msa_packed_ptr,
    pair_rows_ptr,
    pair_cells_ptr,
    output_outer_ptr,
    output_packed_ptr,
    output_rows_ptr,
    output_cells_ptr,
    count,
    groups: tl.constexpr,
    token_major: tl.constexpr,
    depth: tl.constexpr,
    block: tl.constexpr,
):
    tiles = tl.cdiv(tl.cast(count, tl.int64), block)
    for tile in range(tl.program_id(0).to(tl.int64), tiles, tl.num_programs(0).to(tl.int64)):
        virtual = tile * block + tl.arange(0, block).to(tl.int64)
        sample = virtual // groups
        group = virtual % groups
        active = virtual < count
        has_next = active & (virtual < count - 1)
        outer = sample.to(tl.int64) * depth if token_major else tl.load(msa_outer_ptr + sample, active, 0)
        outer_next = (
            (sample.to(tl.int64) + 1) * depth if token_major else tl.load(msa_outer_ptr + sample + 1, has_next, 0)
        )
        packed = tl.load(msa_packed_ptr + sample, active, 0).to(tl.int64)
        packed_next = tl.load(msa_packed_ptr + sample + 1, has_next, 0).to(tl.int64)
        if token_major:
            packed *= depth
            packed_next *= depth
        rows = tl.load(pair_rows_ptr + sample, active, 0).to(tl.int64)
        rows_next = tl.load(pair_rows_ptr + sample + 1, has_next, 0).to(tl.int64)
        cells = tl.load(pair_cells_ptr + sample, active, 0).to(tl.int64)
        cells_next = tl.load(pair_cells_ptr + sample + 1, has_next, 0).to(tl.int64)
        tl.store(output_outer_ptr + virtual, outer * groups + group * (outer_next - outer), active)
        tl.store(output_packed_ptr + virtual, packed * groups + group * (packed_next - packed), active)
        tl.store(output_rows_ptr + virtual, rows * groups + group * (rows_next - rows), active)
        tl.store(output_cells_ptr + virtual, cells * groups + group * (cells_next - cells), active)
