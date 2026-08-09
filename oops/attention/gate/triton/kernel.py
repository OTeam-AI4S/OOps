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

from oops.core.triton import round_tf32


@triton.jit
def _triton_stored_sigmoid(logit, dtype: tl.constexpr):
    if dtype == tl.float16:
        return tl.sigmoid(logit).to(dtype)
    # Squaring a normal half-exponential preserves the representable negative tail.
    decay = tl.exp(-0.5 * tl.abs(logit))
    tail = decay * decay
    inverse = 1.0 / (1.0 + tail)
    return tl.where(logit < 0, tail * inverse, inverse).to(dtype)


@triton.jit
def _row_offsets(rows, tokens, groups, stride_batch, stride_group, stride_token):
    token = rows % tokens
    sample = rows // tokens
    return (sample // groups) * stride_batch + (sample % groups) * stride_group + token * stride_token


@triton.jit
def _column_offsets(columns, stride_head, stride_channel, D: tl.constexpr):
    head = columns // D
    return head * stride_head + (columns - head * D) * stride_channel


@triton.jit
def _tile_iterations(
    num_rows, channels, block_rows: tl.constexpr, block_columns: tl.constexpr, flat_grid: tl.constexpr
):
    if flat_grid:
        row_tiles = tl.cdiv(tl.cast(num_rows, tl.int64), block_rows)
        tiles = row_tiles * tl.cdiv(tl.cast(channels, tl.int64), block_columns)
        first = tl.program_id(0).to(tl.int64)
        step = tl.num_programs(0).to(tl.int64)
    else:
        first = tl.full((), 0, tl.int64)
        tiles = tl.full((), 1, tl.int64)
        step = tiles
        row_tiles = tiles
    return first, tiles, step, row_tiles


@triton.jit
def _tile_coordinates(tile, row_tiles, block_rows: tl.constexpr, block_columns: tl.constexpr, flat_grid: tl.constexpr):
    if flat_grid:
        row_tile, column_tile = tile % row_tiles, tile // row_tiles
    else:
        row_tile, column_tile = tl.program_id(0).to(tl.int64), tl.program_id(1)
    return row_tile * block_rows + tl.arange(0, block_rows), column_tile * block_columns + tl.arange(0, block_columns)


@triton.jit
def _gate_projection_forward(
    single_ptr,
    gate_weight_ptr,
    gate_bias_ptr,
    attention_ptr,
    output_ptr,
    logits_ptr,
    num_rows,
    single_channels,
    stride_single_row,
    stride_single_channel,
    stride_weight_row,
    stride_weight_channel,
    stride_bias,
    tokens,
    groups,
    stride_batch,
    stride_group,
    stride_token,
    stride_head,
    stride_channel,
    H: tl.constexpr,
    D: tl.constexpr,
    block_rows: tl.constexpr,
    block_gate: tl.constexpr,
    block_reduction: tl.constexpr,
    input_precision: tl.constexpr,
    use_tf32_rounding: tl.constexpr,
    has_bias: tl.constexpr,
    compute_product: tl.constexpr,
    store_logits: tl.constexpr,
    flat_grid: tl.constexpr = False,
    round_attention: tl.constexpr = False,
    att_dtype: tl.constexpr = tl.float32,
):
    gate_width: tl.constexpr = H * D
    first, stop, step, row_tiles = _tile_iterations(num_rows, gate_width, block_rows, block_gate, flat_grid)
    target_dtype: tl.constexpr = logits_ptr.dtype.element_ty if store_logits else output_ptr.dtype.element_ty
    for tile in range(first, stop, step):
        rows, columns = _tile_coordinates(tile, row_tiles, block_rows, block_gate, flat_grid)
        reduction = tl.arange(0, block_reduction)
        row_mask = rows < num_rows
        column_mask = columns < gate_width
        accumulator = tl.zeros((block_rows, block_gate), tl.float32)
        reduction_channels = tl.cast(single_channels, tl.int64) if flat_grid else single_channels
        for block in range(tl.cdiv(reduction_channels, block_reduction)):
            channels = block * block_reduction + reduction
            channel_mask = channels < single_channels
            single = tl.load(
                single_ptr + rows[:, None] * stride_single_row + channels[None, :] * stride_single_channel,
                row_mask[:, None] & channel_mask[None, :],
                0.0,
            ).to(target_dtype)
            weight = tl.load(
                gate_weight_ptr + columns[None, :] * stride_weight_row + channels[:, None] * stride_weight_channel,
                column_mask[None, :] & channel_mask[:, None],
                0.0,
            ).to(target_dtype)
            if use_tf32_rounding:
                single = round_tf32(single)
                weight = round_tf32(weight)
            accumulator = tl.dot(single, weight, accumulator, input_precision=input_precision)
        if has_bias:
            bias = tl.load(gate_bias_ptr + columns.to(tl.int64) * stride_bias, column_mask, 0.0)
            accumulator += bias.to(target_dtype).to(tl.float32)[None, :]
        logits = accumulator.to(target_dtype)
        index = rows[:, None] * gate_width + columns[None, :]
        active = row_mask[:, None] & column_mask[None, :]
        if store_logits:
            tl.store(logits_ptr + index, logits, active)
        if compute_product:
            gate = _triton_stored_sigmoid(logits.to(tl.float32), target_dtype).to(tl.float32)
            offset = (
                _row_offsets(rows, tokens, groups, stride_batch, stride_group, stride_token)[:, None]
                + _column_offsets(columns, stride_head, stride_channel, D)[None, :]
            )
            attention = tl.load(attention_ptr + offset, active, 0.0)
            if round_attention:
                attention = attention.to(att_dtype)
            if attention.dtype != target_dtype:
                attention = attention.to(target_dtype)
            attention = attention.to(tl.float32)
            tl.store(output_ptr + index, gate * attention, active)


@triton.jit
def _linear_forward(
    input_ptr,
    weight_ptr,
    bias_ptr,
    output_ptr,
    num_rows,
    out_channels,
    in_channels,
    out_inner_rows,
    stride_input_row,
    stride_input_col,
    stride_weight_k,
    stride_weight_n,
    stride_bias,
    stride_output_batch,
    stride_output_row,
    stride_output_col,
    block_rows: tl.constexpr,
    block_out: tl.constexpr,
    block_reduction: tl.constexpr,
    compute_dtype: tl.constexpr,
    input_precision: tl.constexpr,
    use_tf32_rounding: tl.constexpr,
    has_bias: tl.constexpr,
    add_output: tl.constexpr = False,
    flat_grid: tl.constexpr = False,
    split_output_batch: tl.constexpr = False,
):
    first, stop, step, row_tiles = _tile_iterations(num_rows, out_channels, block_rows, block_out, flat_grid)
    for tile in range(first, stop, step):
        rows, columns = _tile_coordinates(tile, row_tiles, block_rows, block_out, flat_grid)
        reduction = tl.arange(0, block_reduction)
        row_mask = rows < num_rows
        column_mask = columns < out_channels
        accumulator = tl.zeros((block_rows, block_out), tl.float32)
        reduction_channels = tl.cast(in_channels, tl.int64) if flat_grid else in_channels
        for block in range(tl.cdiv(reduction_channels, block_reduction)):
            channels = block * block_reduction + reduction
            channel_mask = channels < in_channels
            left = tl.load(
                input_ptr + rows[:, None] * stride_input_row + channels[None, :] * stride_input_col,
                row_mask[:, None] & channel_mask[None, :],
                0.0,
            ).to(compute_dtype)
            right = tl.load(
                weight_ptr + channels[:, None] * stride_weight_k + columns[None, :] * stride_weight_n,
                channel_mask[:, None] & column_mask[None, :],
                0.0,
            ).to(compute_dtype)
            if use_tf32_rounding:
                left = round_tf32(left)
                right = round_tf32(right)
            accumulator = tl.dot(left, right, accumulator, input_precision=input_precision)
        if has_bias:
            bias = tl.load(bias_ptr + columns.to(tl.int64) * stride_bias, column_mask, 0.0)
            accumulator += bias.to(compute_dtype).to(tl.float32)[None, :]
        if split_output_batch:
            out_row_offsets = (rows // out_inner_rows) * stride_output_batch + (
                rows % out_inner_rows
            ) * stride_output_row
        else:
            out_row_offsets = rows * stride_output_row
        out_ptrs = output_ptr + out_row_offsets[:, None] + columns[None, :] * stride_output_col
        active = row_mask[:, None] & column_mask[None, :]
        result = accumulator.to(compute_dtype)
        if add_output:
            previous = tl.load(out_ptrs, active, 0.0).to(tl.float32)
            result = (previous + result.to(tl.float32)).to(compute_dtype)
        tl.store(out_ptrs, result, active)


@triton.jit
def _gated_output_backward_activation(
    upstream_ptr,
    output_weight_ptr,
    attention_ptr,
    logits_ptr,
    grad_attention_ptr,
    grad_logits_ptr,
    num_rows,
    out_channels,
    stride_upstream_row,
    stride_upstream_col,
    stride_weight_out,
    stride_weight_gate,
    tokens,
    groups,
    stride_batch,
    stride_group,
    stride_token,
    stride_head,
    stride_channel,
    g_stride_batch,
    g_stride_group,
    g_stride_token,
    g_stride_head,
    g_stride_channel,
    H: tl.constexpr,
    D: tl.constexpr,
    block_rows: tl.constexpr,
    block_gate: tl.constexpr,
    block_reduction: tl.constexpr,
    input_precision: tl.constexpr,
    use_tf32_rounding: tl.constexpr,
    need_attention: tl.constexpr,
    need_logits: tl.constexpr,
    flat_grid: tl.constexpr = False,
    round_attention: tl.constexpr = False,
    att_dtype: tl.constexpr = tl.float32,
):
    gate_width: tl.constexpr = H * D
    first, stop, step, row_tiles = _tile_iterations(num_rows, gate_width, block_rows, block_gate, flat_grid)
    target_dtype: tl.constexpr = logits_ptr.dtype.element_ty
    for tile in range(first, stop, step):
        rows, columns = _tile_coordinates(tile, row_tiles, block_rows, block_gate, flat_grid)
        reduction = tl.arange(0, block_reduction)
        row_mask = rows < num_rows
        column_mask = columns < gate_width
        accumulator = tl.zeros((block_rows, block_gate), tl.float32)
        reduction_channels = tl.cast(out_channels, tl.int64) if flat_grid else out_channels
        for block in range(tl.cdiv(reduction_channels, block_reduction)):
            channels = block * block_reduction + reduction
            channel_mask = channels < out_channels
            upstream = tl.load(
                upstream_ptr + rows[:, None] * stride_upstream_row + channels[None, :] * stride_upstream_col,
                row_mask[:, None] & channel_mask[None, :],
                0.0,
            ).to(target_dtype)
            weight = tl.load(
                output_weight_ptr + channels[:, None] * stride_weight_out + columns[None, :] * stride_weight_gate,
                channel_mask[:, None] & column_mask[None, :],
                0.0,
            ).to(target_dtype)
            if use_tf32_rounding:
                upstream = round_tf32(upstream)
                weight = round_tf32(weight)
            accumulator = tl.dot(upstream, weight, accumulator, input_precision=input_precision)
        grad_product = accumulator.to(target_dtype).to(tl.float32)
        index = rows[:, None] * gate_width + columns[None, :]
        active = row_mask[:, None] & column_mask[None, :]
        logits = tl.load(logits_ptr + index, active, 0.0).to(tl.float32)
        gate = _triton_stored_sigmoid(logits, target_dtype).to(tl.float32)
        if need_attention:
            grad_offset = (
                _row_offsets(rows, tokens, groups, g_stride_batch, g_stride_group, g_stride_token)[:, None]
                + _column_offsets(columns, g_stride_head, g_stride_channel, D)[None, :]
            )
            tl.store(grad_attention_ptr + grad_offset, (grad_product * gate).to(target_dtype), active)
        if need_logits:
            offset = (
                _row_offsets(rows, tokens, groups, stride_batch, stride_group, stride_token)[:, None]
                + _column_offsets(columns, stride_head, stride_channel, D)[None, :]
            )
            attention = tl.load(attention_ptr + offset, active, 0.0)
            if round_attention:
                attention = attention.to(att_dtype)
            if attention.dtype != target_dtype:
                attention = attention.to(target_dtype)
            attention = attention.to(tl.float32)
            grad_gate = (grad_product * attention).to(target_dtype).to(tl.float32)
            complement = (1.0 - gate).to(target_dtype).to(tl.float32)
            intermediate = (grad_gate * complement).to(target_dtype).to(tl.float32)
            tl.store(grad_logits_ptr + index, (intermediate * gate).to(target_dtype), active)


@triton.jit
def _gate_jvp_product(
    attention_ptr,
    d_attention_ptr,
    logits_ptr,
    d_logits_ptr,
    d_bias_ptr,
    d_product_ptr,
    num_rows,
    tokens,
    groups,
    stride_batch,
    stride_group,
    stride_token,
    stride_head,
    stride_channel,
    d_att_stride_batch,
    d_att_stride_group,
    d_att_stride_token,
    d_att_stride_head,
    d_att_stride_channel,
    stride_d_bias,
    H: tl.constexpr,
    D: tl.constexpr,
    block_rows: tl.constexpr,
    block_columns: tl.constexpr,
    has_d_logits: tl.constexpr,
    has_d_bias: tl.constexpr,
    has_d_attention: tl.constexpr,
    flat_grid: tl.constexpr = False,
):
    gate_width: tl.constexpr = H * D
    first, stop, step, row_tiles = _tile_iterations(num_rows, gate_width, block_rows, block_columns, flat_grid)
    target_dtype: tl.constexpr = logits_ptr.dtype.element_ty
    for tile in range(first, stop, step):
        rows, columns = _tile_coordinates(tile, row_tiles, block_rows, block_columns, flat_grid)
        row_mask = rows < num_rows
        column_mask = columns < gate_width
        active = row_mask[:, None] & column_mask[None, :]
        index = rows[:, None] * gate_width + columns[None, :]
        logits = tl.load(logits_ptr + index, active, 0.0).to(tl.float32)
        gate = _triton_stored_sigmoid(logits, target_dtype).to(tl.float32)
        total = tl.zeros((block_rows, block_columns), tl.float32)
        if has_d_logits or has_d_bias:
            d_logit = tl.zeros((block_rows, block_columns), tl.float32)
            if has_d_logits:
                d_logit += tl.load(d_logits_ptr + index, active, 0.0).to(target_dtype).to(tl.float32)
            if has_d_bias:
                bias = tl.load(d_bias_ptr + columns.to(tl.int64) * stride_d_bias, column_mask, 0.0)
                d_logit += bias.to(target_dtype).to(tl.float32)[None, :]
            d_logit = d_logit.to(target_dtype).to(tl.float32)
            complement = (1.0 - gate).to(target_dtype).to(tl.float32)
            d_sigmoid = ((d_logit * complement).to(target_dtype).to(tl.float32) * gate).to(target_dtype).to(tl.float32)
            offset = (
                _row_offsets(rows, tokens, groups, stride_batch, stride_group, stride_token)[:, None]
                + _column_offsets(columns, stride_head, stride_channel, D)[None, :]
            )
            attention = tl.load(attention_ptr + offset, active, 0.0).to(target_dtype).to(tl.float32)
            total += (d_sigmoid * attention).to(target_dtype).to(tl.float32)
        if has_d_attention:
            d_offset = (
                _row_offsets(rows, tokens, groups, d_att_stride_batch, d_att_stride_group, d_att_stride_token)[:, None]
                + _column_offsets(columns, d_att_stride_head, d_att_stride_channel, D)[None, :]
            )
            d_att = tl.load(d_attention_ptr + d_offset, active, 0.0).to(target_dtype).to(tl.float32)
            total += (gate * d_att).to(target_dtype).to(tl.float32)
        tl.store(d_product_ptr + index, total.to(target_dtype), active)


@triton.jit
def _permute_packed_rows(
    rows_ptr,
    sizes_ptr,
    out_ptr,
    num_samples,
    total_rows,
    feature_width,
    stride_row,
    stride_head,
    stride_channel,
    D: tl.constexpr,
    RANK: tl.constexpr,
    SOURCE_ORDER: tl.constexpr,
    TARGET_ORDER: tl.constexpr,
    BLOCK_FEATURES: tl.constexpr,
):
    for pos in range(tl.program_id(0).to(tl.int64), tl.cast(total_rows, tl.int64), tl.num_programs(0)):
        offset = tl.full((), 0, tl.int64)
        owner = tl.full((), 0, tl.int64)
        found = False
        for sample in range(num_samples):
            if not found:
                sample_rows = tl.full((), 1, tl.int64)
                for axis in tl.static_range(0, RANK):
                    sample_rows *= tl.load(sizes_ptr + tl.cast(sample, tl.int64) * RANK + axis).to(tl.int64)
                if pos < offset + sample_rows:
                    owner = tl.cast(sample, tl.int64)
                    found = True
                else:
                    offset += sample_rows
        local = pos - offset
        source = tl.full((), 0, tl.int64)
        for target_idx in tl.static_range(0, RANK):
            axis = TARGET_ORDER[RANK - 1 - target_idx]
            extent = tl.load(sizes_ptr + owner * RANK + axis).to(tl.int64)
            coord = local % tl.maximum(extent, 1)
            local //= tl.maximum(extent, 1)
            src_stride = tl.full((), 1, tl.int64)
            seen = False
            for src_idx in tl.static_range(0, RANK):
                src_axis = SOURCE_ORDER[src_idx]
                if seen:
                    src_stride *= tl.load(sizes_ptr + owner * RANK + src_axis).to(tl.int64)
                if src_axis == axis:
                    seen = True
            source += coord * src_stride
        src_row = offset + source
        lanes = tl.arange(0, BLOCK_FEATURES).to(tl.int64)
        for start in range(0, tl.cast(feature_width, tl.int64), BLOCK_FEATURES):
            cols = start + lanes
            live = cols < feature_width
            head = cols // D
            channel = cols - head * D
            vals = tl.load(rows_ptr + src_row * stride_row + head * stride_head + channel * stride_channel, live, 0.0)
            tl.store(out_ptr + pos * feature_width + cols, vals, live)
