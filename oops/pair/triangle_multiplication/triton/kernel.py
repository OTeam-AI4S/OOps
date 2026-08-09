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

from oops.core.triton import negate_float_bits, paged_program_id, round_tf32


@triton.jit
def _logical_program(program_start):
    program = tl.program_id(0)
    if program_start is not None:
        program = tl.cast(program, tl.int64) + tl.cast(program_start, tl.int64)
    return program


@triton.jit
def _triangle_dot(left, right, input_precision: tl.constexpr, fp16_accumulation: tl.constexpr, accumulator):
    if input_precision == "tf32":
        left = round_tf32(left)
        right = round_tf32(right)
    if fp16_accumulation:
        return tl.dot(left, right, accumulator, input_precision=input_precision, out_dtype=tl.float16)
    return tl.dot(left, right, accumulator, input_precision=input_precision)


@triton.jit
def _swizzle_tile_2d(matrix_tile, num_row_tiles, num_col_tiles, group_m: tl.constexpr = 8):
    num_pid_in_group = group_m * num_col_tiles
    group_id = matrix_tile // num_pid_in_group
    first_row_tile = group_id * group_m
    group_size_m = tl.minimum(num_row_tiles - first_row_tile, group_m)
    in_group = matrix_tile % num_pid_in_group
    row_tile = first_row_tile + (in_group % group_size_m)
    col_tile = in_group // group_size_m
    return row_tile, col_tile


@triton.jit
def _gate_products(
    gate,
    value,
    upstream,
    keep,
    activation: tl.constexpr,
    value_vjp: tl.constexpr,
    gate_vjp: tl.constexpr,
    mask_vjp: tl.constexpr,
):
    tail = tl.exp(-tl.abs(gate))
    inverse = 1.0 / (1.0 + tail)
    sigmoid = tl.where(gate < 0.0, tail * inverse, inverse)
    zero = tl.full(gate.shape, 0.0, tl.float32)
    product = value * sigmoid * keep if activation else zero
    grad_value = zero
    grad_gate = zero
    if value_vjp or gate_vjp:
        masked_grad = upstream * keep
        if value_vjp:
            grad_value = masked_grad * sigmoid
        if gate_vjp:
            grad_gate = masked_grad * value * (tail * inverse * inverse)
    grad_mask = upstream * value * sigmoid if mask_vjp else zero
    return product, grad_value, grad_gate, grad_mask


@triton.jit
def _rows_dot_weight(
    activation_ptr,
    row_stride,
    reduction_stride,
    weight_ptr,
    rows,
    row_mask,
    channels,
    channel_mask,
    reduction,
    block_reduction: tl.constexpr,
    input_precision: tl.constexpr,
    fp16_accumulation: tl.constexpr = False,
    output_width=0,
    weight_column_major: tl.constexpr = False,
):
    acc_dtype: tl.constexpr = tl.float16 if fp16_accumulation else tl.float32
    accumulator = tl.zeros((rows.shape[0], channels.shape[0]), acc_dtype)
    for start in range(0, tl.cdiv(tl.cast(reduction, tl.int64), block_reduction)):
        k = start * block_reduction + tl.arange(0, block_reduction)
        k_mask = k < reduction
        activation = tl.load(
            activation_ptr + rows[:, None] * row_stride + k[None, :].to(tl.int64) * reduction_stride,
            mask=row_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        if weight_column_major:
            weight_offset = k[:, None] * output_width + channels[None, :]
        else:
            weight_offset = channels[None, :] * reduction + k[:, None]
        weight = tl.load(
            weight_ptr + weight_offset,
            mask=channel_mask[None, :] & k_mask[:, None],
            other=0.0,
        )
        accumulator = _triangle_dot(activation, weight, input_precision, fp16_accumulation, accumulator)
    return accumulator.to(tl.float32)


@triton.jit
def _rows_dot_value_gate(
    activation_ptr,
    value_weight_ptr,
    gate_weight_ptr,
    rows,
    row_mask,
    channels,
    channel_mask,
    reduction,
    block_reduction: tl.constexpr,
    input_precision: tl.constexpr,
    fp16_accumulation: tl.constexpr = False,
):
    acc_dtype: tl.constexpr = tl.float16 if fp16_accumulation else tl.float32
    value = tl.zeros((rows.shape[0], channels.shape[0]), acc_dtype)
    gate = tl.zeros((rows.shape[0], channels.shape[0]), acc_dtype)
    for start in range(0, tl.cdiv(tl.cast(reduction, tl.int64), block_reduction)):
        k = start * block_reduction + tl.arange(0, block_reduction)
        k_mask = k < reduction
        activation = tl.load(
            activation_ptr + rows[:, None] * reduction + k[None, :],
            mask=row_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        weight_offsets = channels[None, :] * reduction + k[:, None]
        weight_mask = channel_mask[None, :] & k_mask[:, None]
        value_weight = tl.load(value_weight_ptr + weight_offsets, mask=weight_mask, other=0.0)
        gate_weight = tl.load(gate_weight_ptr + weight_offsets, mask=weight_mask, other=0.0)
        value = _triangle_dot(activation, value_weight, input_precision, fp16_accumulation, value)
        gate = _triangle_dot(activation, gate_weight, input_precision, fp16_accumulation, gate)
    return value.to(tl.float32), gate.to(tl.float32)


@triton.jit
def _add_bias(accumulator, bias_ptr, channels, channel_mask, has_bias: tl.constexpr):
    if has_bias:
        accumulator += tl.load(bias_ptr + channels, mask=channel_mask, other=0.0).to(tl.float32)[None, :]
    return accumulator


@triton.jit
def _load_projection_mask(
    mask, cells, live, positions, prefix: tl.constexpr, strides: tl.constexpr, dtype: tl.constexpr
):
    if len(strides) != 0:
        group = cells // positions
        offset = (cells % positions) * strides[-1]
        for axis in tl.static_range(len(prefix) - 1, -1, -1):
            offset += (group % prefix[axis]) * strides[axis]
            group //= prefix[axis]
    else:
        offset = cells
    return tl.load(mask + offset, mask=live, other=0.0).to(dtype).to(tl.float32)


@triton.jit
def _factor_offsets(rows, pitch, row_layout):
    if row_layout is not None:
        size, stride = row_layout
        rows = rows + (rows // size) * (stride - size)
        pitch = tl.cast(size, tl.int64) * stride
    return rows, pitch


@triton.jit
def _gated_projection_forward(
    pair_ptr,
    left_value_weight_ptr,
    left_gate_weight_ptr,
    right_value_weight_ptr,
    right_gate_weight_ptr,
    left_value_bias_ptr,
    left_gate_bias_ptr,
    right_value_bias_ptr,
    right_gate_bias_ptr,
    mask_ptr,
    left_factor_ptr,
    right_factor_ptr,
    num_groups,
    num_positions,
    pair_size,
    hidden_size,
    row_blocks,
    channel_blocks,
    mask_positions,
    has_mask: tl.constexpr,
    need_left: tl.constexpr,
    need_right: tl.constexpr,
    has_left_value_bias: tl.constexpr,
    has_left_gate_bias: tl.constexpr,
    has_right_value_bias: tl.constexpr,
    has_right_gate_bias: tl.constexpr,
    block_rows: tl.constexpr,
    block_channels: tl.constexpr,
    block_reduction: tl.constexpr,
    input_precision: tl.constexpr,
    fp16_accumulation: tl.constexpr,
    mask_prefix: tl.constexpr,
    mask_strides: tl.constexpr,
    share_activation: tl.constexpr = False,
    channel_major: tl.constexpr = True,
    row_layout=None,
    program_start=None,
) -> None:
    program = _logical_program(program_start)
    factor_count: tl.constexpr = (1 if need_left else 0) + (1 if need_right else 0)
    if program_start is not None:
        channel_blocks = tl.cast(channel_blocks, tl.int64)
    combo = program % (factor_count * channel_blocks)
    block = program // (factor_count * channel_blocks)
    physical_factor = combo // channel_blocks
    factor = physical_factor if need_left else 1
    group = block // row_blocks
    rows = (block % row_blocks).to(tl.int64) * block_rows + tl.arange(0, block_rows)
    channels = tl.cast(combo % channel_blocks, tl.int64) * block_channels + tl.arange(0, block_channels)
    pitch = tl.cast(num_positions, tl.int64)
    row_mask = rows < pitch
    channel_mask = channels < hidden_size
    pair_rows = pair_ptr + group.to(tl.int64) * num_positions * pair_size
    if factor == 0:
        value_weight_ptr = left_value_weight_ptr
        gate_weight_ptr = left_gate_weight_ptr
    else:
        value_weight_ptr = right_value_weight_ptr
        gate_weight_ptr = right_gate_weight_ptr
    if share_activation:
        value, gate = _rows_dot_value_gate(
            pair_rows,
            value_weight_ptr,
            gate_weight_ptr,
            rows,
            row_mask,
            channels,
            channel_mask,
            pair_size,
            block_reduction,
            input_precision,
            fp16_accumulation,
        )
    else:
        value = _rows_dot_weight(
            pair_rows,
            pair_size,
            1,
            value_weight_ptr,
            rows,
            row_mask,
            channels,
            channel_mask,
            pair_size,
            block_reduction,
            input_precision,
            fp16_accumulation,
        )
        gate = _rows_dot_weight(
            pair_rows,
            pair_size,
            1,
            gate_weight_ptr,
            rows,
            row_mask,
            channels,
            channel_mask,
            pair_size,
            block_reduction,
            input_precision,
            fp16_accumulation,
        )
    if factor == 0:
        value = _add_bias(value, left_value_bias_ptr, channels, channel_mask, has_left_value_bias)
        gate = _add_bias(gate, left_gate_bias_ptr, channels, channel_mask, has_left_gate_bias)
    else:
        value = _add_bias(value, right_value_bias_ptr, channels, channel_mask, has_right_value_bias)
        gate = _add_bias(gate, right_gate_bias_ptr, channels, channel_mask, has_right_gate_bias)
    if has_mask:
        keep = _load_projection_mask(
            mask_ptr,
            group.to(tl.int64) * num_positions + rows,
            row_mask,
            mask_positions,
            mask_prefix,
            mask_strides,
            pair_ptr.dtype.element_ty,
        )
        keep = keep[:, None]
    else:
        keep = tl.full((), 1.0, tl.float32)
    result, _, _, _ = _gate_products(gate, value, gate, keep, True, False, False, False)
    factor_ptr = tl.where(factor == 0, left_factor_ptr, right_factor_ptr)
    rows, pitch = _factor_offsets(rows, pitch, row_layout)
    factor_rows = factor_ptr + group.to(tl.int64) * hidden_size * pitch
    if channel_major:
        tl.store(
            factor_rows + channels[:, None].to(tl.int64) * pitch + rows[None, :],
            tl.trans(result),
            mask=channel_mask[:, None] & row_mask[None, :],
        )
    else:
        tl.store(
            factor_rows + rows[:, None] * hidden_size + channels[None, :],
            result,
            mask=row_mask[:, None] & channel_mask[None, :],
        )


@triton.jit
def _gated_projection_backward(
    pair_ptr,
    left_value_weight_ptr,
    left_gate_weight_ptr,
    right_value_weight_ptr,
    right_gate_weight_ptr,
    left_value_bias_ptr,
    left_gate_bias_ptr,
    right_value_bias_ptr,
    right_gate_bias_ptr,
    mask_ptr,
    grad_left_factor_ptr,
    grad_right_factor_ptr,
    grad_packed_ptr,  # Present projection slots are H columns each; the output-gate slot is trailing C.
    grad_mask_partial_ptr,
    num_groups,
    num_positions,
    pair_size,
    hidden_size,
    packed_width,
    row_blocks,
    channel_blocks,
    mask_positions,
    has_mask: tl.constexpr,
    need_grad_mask: tl.constexpr,
    need_left: tl.constexpr,
    need_right: tl.constexpr,
    has_left_value_slot: tl.constexpr,
    has_left_gate_slot: tl.constexpr,
    has_right_value_slot: tl.constexpr,
    has_right_gate_slot: tl.constexpr,
    has_left_value_bias: tl.constexpr,
    has_left_gate_bias: tl.constexpr,
    has_right_value_bias: tl.constexpr,
    has_right_gate_bias: tl.constexpr,
    block_rows: tl.constexpr,
    block_channels: tl.constexpr,
    block_reduction: tl.constexpr,
    input_precision: tl.constexpr,
    fp16_accumulation: tl.constexpr,
    mask_prefix: tl.constexpr,
    mask_strides: tl.constexpr,
    share_activation: tl.constexpr = False,
    channel_major: tl.constexpr = True,
    program_start=None,
) -> None:
    program = _logical_program(program_start)
    factor_count: tl.constexpr = (1 if need_left else 0) + (1 if need_right else 0)
    left_gate_slot: tl.constexpr = 1 if has_left_value_slot else 0
    right_value_slot: tl.constexpr = left_gate_slot + (1 if has_left_gate_slot else 0)
    right_gate_slot: tl.constexpr = right_value_slot + (1 if has_right_value_slot else 0)
    if program_start is not None:
        channel_blocks = tl.cast(channel_blocks, tl.int64)
    combo = program % (factor_count * channel_blocks)
    block = program // (factor_count * channel_blocks)
    physical_factor = combo // channel_blocks
    factor = physical_factor if need_left else 1
    group = block // row_blocks
    rows = (block % row_blocks).to(tl.int64) * block_rows + tl.arange(0, block_rows)
    channels = tl.cast(combo % channel_blocks, tl.int64) * block_channels + tl.arange(0, block_channels)
    pitch = tl.cast(num_positions, tl.int64)
    row_mask = rows < pitch
    channel_mask = channels < hidden_size
    tile_mask = row_mask[:, None] & channel_mask[None, :]
    pair_rows = pair_ptr + group.to(tl.int64) * num_positions * pair_size
    if factor == 0:
        value_weight_ptr = left_value_weight_ptr
        gate_weight_ptr = left_gate_weight_ptr
    else:
        value_weight_ptr = right_value_weight_ptr
        gate_weight_ptr = right_gate_weight_ptr
    need_both: tl.constexpr = need_grad_mask or (
        (not need_left or has_left_gate_slot) and (not need_right or has_right_gate_slot)
    )
    if share_activation and need_both:
        value, gate = _rows_dot_value_gate(
            pair_rows,
            value_weight_ptr,
            gate_weight_ptr,
            rows,
            row_mask,
            channels,
            channel_mask,
            pair_size,
            block_reduction,
            input_precision,
            fp16_accumulation,
        )
    else:
        if need_grad_mask or (has_left_gate_slot and has_right_gate_slot):
            value = _rows_dot_weight(
                pair_rows,
                pair_size,
                1,
                value_weight_ptr,
                rows,
                row_mask,
                channels,
                channel_mask,
                pair_size,
                block_reduction,
                input_precision,
                fp16_accumulation,
            )
        else:
            value = tl.zeros((block_rows, block_channels), tl.float32)
            if factor == 0:
                if has_left_gate_slot:
                    value = _rows_dot_weight(
                        pair_rows,
                        pair_size,
                        1,
                        value_weight_ptr,
                        rows,
                        row_mask,
                        channels,
                        channel_mask,
                        pair_size,
                        block_reduction,
                        input_precision,
                        fp16_accumulation,
                    )
            else:
                if has_right_gate_slot:
                    value = _rows_dot_weight(
                        pair_rows,
                        pair_size,
                        1,
                        value_weight_ptr,
                        rows,
                        row_mask,
                        channels,
                        channel_mask,
                        pair_size,
                        block_reduction,
                        input_precision,
                        fp16_accumulation,
                    )
        gate = _rows_dot_weight(
            pair_rows,
            pair_size,
            1,
            gate_weight_ptr,
            rows,
            row_mask,
            channels,
            channel_mask,
            pair_size,
            block_reduction,
            input_precision,
            fp16_accumulation,
        )
    if factor == 0:
        value = _add_bias(value, left_value_bias_ptr, channels, channel_mask, has_left_value_bias)
        gate = _add_bias(gate, left_gate_bias_ptr, channels, channel_mask, has_left_gate_bias)
    else:
        value = _add_bias(value, right_value_bias_ptr, channels, channel_mask, has_right_value_bias)
        gate = _add_bias(gate, right_gate_bias_ptr, channels, channel_mask, has_right_gate_bias)
    grad_factor_ptr = tl.where(factor == 0, grad_left_factor_ptr, grad_right_factor_ptr)
    grad_rows = grad_factor_ptr + group.to(tl.int64) * hidden_size * pitch
    if channel_major:
        grad_factor = tl.trans(
            tl.load(
                grad_rows + channels[:, None].to(tl.int64) * pitch + rows[None, :],
                mask=channel_mask[:, None] & row_mask[None, :],
                other=0.0,
            )
        ).to(tl.float32)
    else:
        grad_factor = tl.load(
            grad_rows + rows[:, None] * hidden_size + channels[None, :],
            mask=tile_mask,
            other=0.0,
        ).to(tl.float32)
    if has_mask:
        keep = _load_projection_mask(
            mask_ptr,
            group.to(tl.int64) * num_positions + rows,
            row_mask,
            mask_positions,
            mask_prefix,
            mask_strides,
            pair_ptr.dtype.element_ty,
        )
        keep = keep[:, None]
    else:
        keep = tl.full((), 1.0, tl.float32)
    _, grad_value_term, grad_gate_term, grad_mask_term = _gate_products(
        gate,
        value,
        grad_factor,
        keep,
        False,
        has_left_value_slot or has_right_value_slot,
        has_left_gate_slot or has_right_gate_slot,
        need_grad_mask,
    )
    if need_grad_mask:
        tl.store(
            grad_mask_partial_ptr + (tl.cast(combo, tl.int64) * num_groups + group) * num_positions + rows,
            tl.sum(grad_mask_term, axis=1),
            mask=row_mask,
        )
    packed_rows = grad_packed_ptr + (group.to(tl.int64) * num_positions + rows)[:, None] * packed_width
    if has_left_value_slot and has_left_gate_slot and has_right_value_slot and has_right_gate_slot:
        columns = (2 * tl.cast(factor, tl.int64) * hidden_size + channels)[None, :]
        tl.store(packed_rows + columns, grad_value_term, mask=tile_mask)
        tl.store(
            packed_rows + columns + hidden_size,
            grad_gate_term,
            mask=tile_mask,
        )
    else:
        if factor == 0:
            if has_left_value_slot:
                tl.store(packed_rows + channels[None, :], grad_value_term, mask=tile_mask)
            if has_left_gate_slot:
                tl.store(
                    packed_rows + left_gate_slot * tl.cast(hidden_size, tl.int64) + channels[None, :],
                    grad_gate_term,
                    mask=tile_mask,
                )
        else:
            if has_right_value_slot:
                tl.store(
                    packed_rows + right_value_slot * tl.cast(hidden_size, tl.int64) + channels[None, :],
                    grad_value_term,
                    mask=tile_mask,
                )
            if has_right_gate_slot:
                tl.store(
                    packed_rows + right_gate_slot * tl.cast(hidden_size, tl.int64) + channels[None, :],
                    grad_gate_term,
                    mask=tile_mask,
                )


@triton.jit
def _read_channel_major_tile(input_ptr, row_offsets, row_mask, channels, hidden_size, num_positions):
    channel_mask = channels < hidden_size
    valid = channel_mask[:, None] & row_mask[None, :]
    offsets = channels[:, None].to(tl.int64) * num_positions + row_offsets[None, :]
    return tl.load(input_ptr + offsets, mask=valid, other=0.0).to(tl.float32), valid


@triton.jit
def _store_normalized_tile(ptr, weight_ptr, bias_ptr, row_offsets, channels, channel_mask, valid, centered, rstd):
    weight = tl.load(weight_ptr + channels, mask=channel_mask, other=1.0).to(tl.float32)
    bias = tl.load(bias_ptr + channels, mask=channel_mask, other=0.0).to(tl.float32)
    offsets = channels[:, None] + row_offsets[None, :]
    tl.store(ptr + offsets, centered * rstd[None, :] * weight[:, None] + bias[:, None], mask=valid)


@triton.jit
def _channel_major_layer_norm(
    input_ptr,
    weight_ptr,
    bias_ptr,
    normalized_ptr,
    mean_ptr,
    rstd_ptr,
    num_positions,
    hidden_size,
    row_blocks,
    eps,
    write_statistics: tl.constexpr,
    write_normalized: tl.constexpr,
    block_rows: tl.constexpr,
    block_channels: tl.constexpr,
    tiled_hidden: tl.constexpr,
    program_start=None,
) -> None:
    program = _logical_program(program_start)
    group = program // row_blocks
    rows = (program % row_blocks).to(tl.int64) * block_rows + tl.arange(0, block_rows)
    channels = tl.arange(0, block_channels)
    pitch = tl.cast(num_positions, tl.int64)
    row_mask = rows < pitch
    row_offsets = group.to(tl.int64) * hidden_size * pitch + rows
    value, valid = _read_channel_major_tile(input_ptr, row_offsets, row_mask, channels, hidden_size, pitch)
    count = block_channels if tiled_hidden else hidden_size
    mean = tl.sum(value, axis=0) / count
    centered = tl.where(valid, value - mean[None, :], 0.0)
    variance = tl.sum(centered * centered, axis=0) / count
    if tiled_hidden:
        hidden_end = tl.cast(hidden_size, tl.int64)
        for start in range(block_channels, hidden_end, block_channels):
            tile_channels = start + channels
            tile, tile_mask = _read_channel_major_tile(
                input_ptr, row_offsets, row_mask, tile_channels, hidden_size, pitch
            )
            tile_count = tl.minimum(block_channels, hidden_end - start)
            local_mean = tl.sum(tile, axis=0) / tile_count
            local_centered = tl.where(tile_mask, tile - local_mean[None, :], 0.0)
            local_variance = tl.sum(local_centered * local_centered, axis=0) / tile_count
            share = tile_count.to(tl.float32) / (start + tile_count)
            delta = local_mean - mean
            variance = (1.0 - share) * (variance + share * delta * delta) + share * local_variance
            mean += share * delta
        centered = tl.where(valid, value - mean[None, :], 0.0)
    rstd = tl.rsqrt(variance + eps)
    if write_normalized:
        norm_offsets = (group.to(tl.int64) * pitch + rows) * hidden_size
        _store_normalized_tile(
            normalized_ptr,
            weight_ptr,
            bias_ptr,
            norm_offsets,
            channels,
            channels < hidden_size,
            valid,
            centered,
            rstd,
        )
        if tiled_hidden:
            for start in range(block_channels, hidden_end, block_channels):
                tile_channels = start + channels
                tile, tile_mask = _read_channel_major_tile(
                    input_ptr, row_offsets, row_mask, tile_channels, hidden_size, pitch
                )
                _store_normalized_tile(
                    normalized_ptr,
                    weight_ptr,
                    bias_ptr,
                    norm_offsets,
                    tile_channels,
                    tile_channels < hidden_size,
                    tile_mask,
                    tile - mean[None, :],
                    rstd,
                )
    if write_statistics:
        tl.store(mean_ptr + group.to(tl.int64) * num_positions + rows, mean, mask=row_mask)
        tl.store(rstd_ptr + group.to(tl.int64) * num_positions + rows, rstd, mask=row_mask)


@triton.jit
def _output_rows(row_start, row_offsets, packed_cells, packed_samples):
    rows = row_start + row_offsets
    if packed_cells is not None:
        cell = row_start % packed_cells
        sample = row_start // packed_cells
        # A tile contained in one sample plane needs only scalar division.
        if cell + row_offsets.shape[0] <= packed_cells:
            rows = (cell + row_offsets) * packed_samples + sample
        else:
            rows = (rows % packed_cells) * packed_samples + rows // packed_cells
    return rows


@triton.jit
def _gated_output_forward(
    normalized_ptr,
    pair_ptr,
    output_weight_ptr,
    output_gate_weight_ptr,
    output_bias_ptr,
    output_gate_bias_ptr,
    output_ptr,
    num_positions,
    pair_size,
    hidden_size,
    row_blocks,
    channel_blocks,
    has_output_bias: tl.constexpr,
    has_output_gate_bias: tl.constexpr,
    block_rows: tl.constexpr,
    block_channels: tl.constexpr,
    block_reduction: tl.constexpr,
    input_precision: tl.constexpr,
    fp16_accumulation: tl.constexpr,
    packed_cells=None,
    packed_samples=None,
    program_start=None,
) -> None:
    program = _logical_program(program_start)
    block = program // channel_blocks
    group = block // row_blocks
    row_start = (block % row_blocks).to(tl.int64) * block_rows
    row_offsets = tl.arange(0, block_rows)
    rows = row_start + row_offsets
    channels = tl.cast(program % channel_blocks, tl.int64) * block_channels + tl.arange(0, block_channels)
    row_mask = rows < num_positions
    channel_mask = channels < pair_size
    normalized_rows = normalized_ptr + group.to(tl.int64) * num_positions * hidden_size
    pair_rows = pair_ptr + group.to(tl.int64) * num_positions * pair_size
    value = _rows_dot_weight(
        normalized_rows,
        hidden_size,
        1,
        output_weight_ptr,
        rows,
        row_mask,
        channels,
        channel_mask,
        hidden_size,
        block_reduction,
        input_precision,
        fp16_accumulation,
    )
    gate = _rows_dot_weight(
        pair_rows,
        pair_size,
        1,
        output_gate_weight_ptr,
        rows,
        row_mask,
        channels,
        channel_mask,
        pair_size,
        block_reduction,
        input_precision,
        fp16_accumulation,
    )
    value = _add_bias(value, output_bias_ptr, channels, channel_mask, has_output_bias)
    gate = _add_bias(gate, output_gate_bias_ptr, channels, channel_mask, has_output_gate_bias)
    product, _, _, _ = _gate_products(gate, value, gate, tl.full((), 1.0, tl.float32), True, False, False, False)
    output_rows = _output_rows(
        group.to(tl.int64) * num_positions + row_start, row_offsets, packed_cells, packed_samples
    )
    tl.store(
        output_ptr + output_rows[:, None] * pair_size + channels[None, :],
        product,
        mask=row_mask[:, None] & channel_mask[None, :],
    )


@triton.jit
def _gated_output_backward(
    upstream_ptr,
    normalized_ptr,
    pair_ptr,
    output_weight_ptr,
    output_gate_weight_ptr,
    output_bias_ptr,
    output_gate_bias_ptr,
    grad_value_ptr,
    grad_packed_ptr,
    num_positions,
    pair_size,
    hidden_size,
    packed_width,
    row_blocks,
    channel_blocks,
    has_output_bias: tl.constexpr,
    has_output_gate_bias: tl.constexpr,
    need_grad_value: tl.constexpr,
    need_grad_gate: tl.constexpr,
    block_rows: tl.constexpr,
    block_channels: tl.constexpr,
    block_reduction: tl.constexpr,
    input_precision: tl.constexpr,
    fp16_accumulation: tl.constexpr,
    upstream_is_scalar: tl.constexpr,
    upstream_row_stride=None,
    packed_cells=None,
    packed_samples=None,
    program_start=None,
) -> None:
    program = _logical_program(program_start)
    block = program // channel_blocks
    group = block // row_blocks
    row_start = (block % row_blocks).to(tl.int64) * block_rows
    row_offsets = tl.arange(0, block_rows)
    rows = row_start + row_offsets
    channels = tl.cast(program % channel_blocks, tl.int64) * block_channels + tl.arange(0, block_channels)
    row_mask = rows < num_positions
    channel_mask = channels < pair_size
    tile_mask = row_mask[:, None] & channel_mask[None, :]
    pair_rows = pair_ptr + group.to(tl.int64) * num_positions * pair_size
    if need_grad_gate:
        normalized_rows = normalized_ptr + group.to(tl.int64) * num_positions * hidden_size
        value = _rows_dot_weight(
            normalized_rows,
            hidden_size,
            1,
            output_weight_ptr,
            rows,
            row_mask,
            channels,
            channel_mask,
            hidden_size,
            block_reduction,
            input_precision,
            fp16_accumulation,
        )
    gate = _rows_dot_weight(
        pair_rows,
        pair_size,
        1,
        output_gate_weight_ptr,
        rows,
        row_mask,
        channels,
        channel_mask,
        pair_size,
        block_reduction,
        input_precision,
        fp16_accumulation,
    )
    if need_grad_gate:
        value = _add_bias(value, output_bias_ptr, channels, channel_mask, has_output_bias)
    gate = _add_bias(gate, output_gate_bias_ptr, channels, channel_mask, has_output_gate_bias)
    positions = (group.to(tl.int64) * num_positions + rows)[:, None]
    if upstream_is_scalar:
        upstream = tl.where(tile_mask, tl.load(upstream_ptr).to(tl.float32), 0.0)
    else:
        grad_rows = _output_rows(
            group.to(tl.int64) * num_positions + row_start, row_offsets, packed_cells, packed_samples
        )
        row_stride = pair_size if upstream_row_stride is None else upstream_row_stride
        upstream = tl.load(
            upstream_ptr + grad_rows[:, None] * row_stride + channels[None, :], mask=tile_mask, other=0.0
        ).to(tl.float32)
    _, grad_value_term, grad_gate_term, _ = _gate_products(
        gate,
        value if need_grad_gate else gate,
        upstream,
        tl.full((), 1.0, tl.float32),
        False,
        need_grad_value,
        need_grad_gate,
        False,
    )
    if need_grad_value:
        tl.store(grad_value_ptr + positions * pair_size + channels[None, :], grad_value_term, mask=tile_mask)
    if need_grad_gate:
        tl.store(
            grad_packed_ptr + positions * packed_width + (packed_width - pair_size + channels)[None, :],
            grad_gate_term,
            mask=tile_mask,
        )


@triton.jit
def _read_output_norm_gradient(upstream_ptr, positions, row_mask, hidden, hidden_mask, row_stride):
    return tl.load(
        upstream_ptr + positions[:, None] * row_stride + hidden[None, :],
        mask=row_mask[:, None] & hidden_mask[None, :],
        other=0.0,
    )


@triton.jit
def _read_output_norm_tile(ptr, bases, row_mask, hidden, hidden_mask, mean, rstd, num_positions):
    offsets = bases[:, None] + hidden[None, :].to(tl.int64) * num_positions
    valid = row_mask[:, None] & hidden_mask[None, :]
    values = tl.load(ptr + offsets, mask=valid, other=0.0).to(tl.float32)
    normalized = tl.where(hidden_mask[None, :], (values - mean[:, None]) * rstd[:, None], 0.0)
    return normalized, valid


@triton.jit
def _output_norm_grad_affine(grad_normalized, weight_ptr, hidden, hidden_mask):
    weight = tl.load(weight_ptr + hidden, mask=hidden_mask, other=1.0).to(tl.float32)
    return grad_normalized * weight[None, :]


@triton.jit(do_not_specialize=("wave_blocks", "block_start", "row_start"))
def _layer_norm_transpose_backward(
    projected_ptr,
    combined_ptr,
    norm_weight_ptr,
    mean_ptr,
    rstd_ptr,
    grad_combined_ptr,
    grad_norm_weight_partial_ptr,
    grad_norm_bias_partial_ptr,
    num_positions,
    hidden_size,
    row_blocks,
    wave_blocks,
    num_programs,
    need_grad_combined: tl.constexpr,
    need_norm_weight: tl.constexpr,
    need_norm_bias: tl.constexpr,
    block_rows: tl.constexpr,
    block_hidden: tl.constexpr,
    tiled_hidden: tl.constexpr,
    row_layout=None,
    block_start=None,
    row_start=None,
    projected_row_stride=None,
) -> None:
    program = tl.program_id(0)
    projected_stride = hidden_size if projected_row_stride is None else projected_row_stride
    hidden = tl.arange(0, block_hidden)
    hidden_mask = hidden < hidden_size
    if need_norm_weight:
        grad_norm_weight = tl.zeros((block_hidden,), tl.float32)
    if need_norm_bias:
        grad_norm_bias = tl.zeros((block_hidden,), tl.float32)
    pitch = tl.cast(num_positions, tl.int64)
    for tile in range(program.to(tl.int64), tl.cast(wave_blocks, tl.int64), num_programs):
        block = tile if block_start is None else tile + tl.cast(block_start, tl.int64)
        group = block // row_blocks
        grad_rows = (block % row_blocks) * block_rows + tl.arange(0, block_rows)
        rows = grad_rows
        grad_pitch = pitch
        row_mask = rows < pitch
        if row_layout is not None:
            width, stride = row_layout
            grad_pitch = tl.cast(width, tl.int64) * stride
            query = grad_rows // stride
            key = grad_rows % stride
            rows = query * width + key
            row_mask = (grad_rows < grad_pitch) & (key < width)
        positions = group * num_positions + rows
        projected_rows = positions if row_start is None else positions - tl.cast(row_start, tl.int64)
        grad_inputs = (projected_ptr, projected_rows, row_mask)
        grad_normalized = _read_output_norm_gradient(*grad_inputs, hidden, hidden_mask, projected_stride)
        if need_grad_combined or need_norm_weight:
            mean = tl.load(mean_ptr + positions, mask=row_mask, other=0.0)
            rstd = tl.load(rstd_ptr + positions, mask=row_mask, other=0.0)
            bases = group * hidden_size * pitch + rows
            norm_inputs = (combined_ptr, bases, row_mask)
            norm_options = (mean, rstd, pitch)
            normalized, valid = _read_output_norm_tile(*norm_inputs, hidden, hidden_mask, *norm_options)
        if need_grad_combined:
            grad_affine = _output_norm_grad_affine(grad_normalized, norm_weight_ptr, hidden, hidden_mask)
            grad_sum = tl.sum(grad_affine, axis=1)
            grad_projection = tl.sum(grad_affine * normalized, axis=1)
            if tiled_hidden:
                for start in range(block_hidden, tl.cast(hidden_size, tl.int64), block_hidden):
                    tile_hidden = start + hidden
                    tile_mask = tile_hidden < hidden_size
                    tile_grad = _read_output_norm_gradient(*grad_inputs, tile_hidden, tile_mask, projected_stride)
                    tile_norm, _ = _read_output_norm_tile(*norm_inputs, tile_hidden, tile_mask, *norm_options)
                    tile_affine = _output_norm_grad_affine(tile_grad, norm_weight_ptr, tile_hidden, tile_mask)
                    grad_sum += tl.sum(tile_affine, axis=1)
                    grad_projection += tl.sum(tile_affine * tile_norm, axis=1)
            grad_mean = grad_sum / hidden_size
            grad_normalized_mean = grad_projection / hidden_size
            grad_combined = (grad_affine - grad_mean[:, None] - normalized * grad_normalized_mean[:, None]) * rstd[
                :, None
            ]
            grad_bases = group * hidden_size * grad_pitch + grad_rows
            grad_offsets = grad_bases[:, None] + hidden[None, :].to(tl.int64) * grad_pitch
            tl.store(grad_combined_ptr + grad_offsets, grad_combined, mask=valid)
        if need_norm_weight:
            grad_norm_weight += tl.sum(grad_normalized * normalized, axis=0)
        if need_norm_bias:
            grad_norm_bias += tl.sum(grad_normalized, axis=0)
        if tiled_hidden:
            for start in range(block_hidden, tl.cast(hidden_size, tl.int64), block_hidden):
                tile_hidden = start + hidden
                tile_mask = tile_hidden < hidden_size
                tile_grad = _read_output_norm_gradient(*grad_inputs, tile_hidden, tile_mask, projected_stride)
                if need_grad_combined or need_norm_weight:
                    tile_norm, tile_valid = _read_output_norm_tile(*norm_inputs, tile_hidden, tile_mask, *norm_options)
                if need_grad_combined:
                    tile_affine = _output_norm_grad_affine(tile_grad, norm_weight_ptr, tile_hidden, tile_mask)
                    update = (tile_affine - grad_mean[:, None] - tile_norm * grad_normalized_mean[:, None]) * rstd[
                        :, None
                    ]
                    grad_offsets = grad_bases[:, None] + tile_hidden[None, :].to(tl.int64) * grad_pitch
                    tl.store(grad_combined_ptr + grad_offsets, update, mask=tile_valid)
                partial = program.to(tl.int64) * hidden_size + tile_hidden
                if need_norm_weight:
                    previous = tl.load(grad_norm_weight_partial_ptr + partial, tile_mask & (tile != program), 0.0)
                    tl.store(
                        grad_norm_weight_partial_ptr + partial, previous + tl.sum(tile_grad * tile_norm, 0), tile_mask
                    )
                if need_norm_bias:
                    previous = tl.load(grad_norm_bias_partial_ptr + partial, tile_mask & (tile != program), 0.0)
                    tl.store(grad_norm_bias_partial_ptr + partial, previous + tl.sum(tile_grad, 0), tile_mask)
    partial = program.to(tl.int64) * hidden_size + hidden
    if need_norm_weight:
        tl.store(grad_norm_weight_partial_ptr + partial, grad_norm_weight, mask=hidden_mask)
    if need_norm_bias:
        tl.store(grad_norm_bias_partial_ptr + partial, grad_norm_bias, mask=hidden_mask)


@triton.jit
def _triangle_gemm_tile(
    left_ptr,
    right_ptr,
    output_ptr,
    input_base,
    output_base,
    stride,
    size,
    rows,
    columns,
    transpose_left: tl.constexpr,
    transpose_right: tl.constexpr,
    block_rows: tl.constexpr,
    block_columns: tl.constexpr,
    block_reduction: tl.constexpr,
    input_precision: tl.constexpr,
    fp16_accumulation: tl.constexpr,
) -> None:
    row_mask = rows < size
    column_mask = columns < size
    acc_dtype: tl.constexpr = tl.float16 if fp16_accumulation else tl.float32
    accumulator = tl.zeros((block_rows, block_columns), dtype=acc_dtype)
    for reduction_start in range(0, size, block_reduction):
        reduction = reduction_start + tl.arange(0, block_reduction).to(tl.int64)
        reduction_mask = reduction < size
        if transpose_left:
            left_offsets = reduction[None, :] * stride + rows[:, None]
        else:
            left_offsets = rows[:, None] * stride + reduction[None, :]
        if transpose_right:
            right_offsets = columns[None, :] * stride + reduction[:, None]
        else:
            right_offsets = reduction[:, None] * stride + columns[None, :]
        left = tl.load(
            left_ptr + input_base + left_offsets,
            mask=row_mask[:, None] & reduction_mask[None, :],
            other=0.0,
        )
        right = tl.load(
            right_ptr + input_base + right_offsets,
            mask=reduction_mask[:, None] & column_mask[None, :],
            other=0.0,
        )
        accumulator = _triangle_dot(left, right, input_precision, fp16_accumulation, accumulator)
    tl.store(
        output_ptr + output_base + rows[:, None] * size + columns[None, :],
        accumulator,
        mask=row_mask[:, None] & column_mask[None, :],
    )


@triton.jit
def _triangle_contraction(
    left_ptr,
    right_ptr,
    sample_row_offsets_ptr,
    output_ptr,
    num_samples,
    num_tokens,
    total_positions,
    hidden_size,
    num_programs,
    has_offsets: tl.constexpr,
    transpose_left: tl.constexpr,
    transpose_right: tl.constexpr,
    block_rows: tl.constexpr,
    block_columns: tl.constexpr,
    block_reduction: tl.constexpr,
    input_precision: tl.constexpr,
    fp16_accumulation: tl.constexpr,
    input_stride=None,
    program_start=None,
) -> None:
    if not has_offsets:
        program = paged_program_id(program_start)
        size = tl.cast(num_tokens, tl.int64)
        num_row_tiles = tl.cdiv(size, block_rows)
        num_column_tiles = tl.cdiv(size, block_columns)
        tiles_per_matrix = num_row_tiles * num_column_tiles
        matrix_id = program // tiles_per_matrix
        matrix_tile = program - matrix_id * tiles_per_matrix
        row_tile, column_tile = _swizzle_tile_2d(matrix_tile, num_row_tiles, num_column_tiles)
        rows = row_tile * block_rows + tl.arange(0, block_rows).to(tl.int64)
        columns = column_tile * block_columns + tl.arange(0, block_columns).to(tl.int64)
        stride = tl.cast(input_stride, tl.int64)
        _triangle_gemm_tile(
            left_ptr,
            right_ptr,
            output_ptr,
            matrix_id * size * stride,
            matrix_id * size * size,
            stride,
            size,
            rows,
            columns,
            transpose_left,
            transpose_right,
            block_rows,
            block_columns,
            block_reduction,
            input_precision,
            fp16_accumulation,
        )
    else:
        tile_index = tl.program_id(0).to(tl.int64)
        last_problem_end = tile_index * 0
        cell_start = tile_index * 0
        total_positions = tl.cast(total_positions, tl.int64)
        hidden_size = tl.cast(hidden_size, tl.int64)

        for segment in range(0, num_tokens):
            sample = segment % num_samples
            row_start = tl.load(sample_row_offsets_ptr + sample).to(tl.int64)
            row_end = tl.load(sample_row_offsets_ptr + sample + 1).to(tl.int64)
            size = row_end - row_start
            num_row_tiles = tl.cdiv(size, block_rows)
            num_column_tiles = tl.cdiv(size, block_columns)
            tiles_per_matrix = num_row_tiles * num_column_tiles
            problem_end = last_problem_end + hidden_size * tiles_per_matrix

            while tile_index >= last_problem_end and tile_index < problem_end:
                local_tile = tile_index - last_problem_end
                channel = local_tile // tiles_per_matrix
                matrix_tile = local_tile - channel * tiles_per_matrix
                row_tile, column_tile = _swizzle_tile_2d(matrix_tile, num_row_tiles, num_column_tiles)
                rows = row_tile * block_rows + tl.arange(0, block_rows).to(tl.int64)
                columns = column_tile * block_columns + tl.arange(0, block_columns).to(tl.int64)
                channel_base = channel * total_positions + cell_start
                _triangle_gemm_tile(
                    left_ptr,
                    right_ptr,
                    output_ptr,
                    channel_base,
                    channel_base,
                    size,
                    size,
                    rows,
                    columns,
                    transpose_left,
                    transpose_right,
                    block_rows,
                    block_columns,
                    block_reduction,
                    input_precision,
                    fp16_accumulation,
                )
                tile_index += num_programs

            last_problem_end = problem_end
            cell_start += size * size


@triton.jit
def _grad_pair_gemm(
    grad_ptr,
    weight_ptr,
    output_ptr,
    num_rows,
    pair_size,
    packed_width,
    block_rows: tl.constexpr,
    block_channels: tl.constexpr,
    block_reduction: tl.constexpr,
    input_precision: tl.constexpr,
    fp16_accumulation: tl.constexpr,
    program_start=None,
) -> None:
    local = paged_program_id(program_start)
    tiles_n = tl.cdiv(pair_size, block_channels)
    tile_m, tile_n = tl.swizzle2d(local // tiles_n, local % tiles_n, tl.cdiv(num_rows, block_rows), tiles_n, 8)
    rows = tile_m * block_rows + tl.arange(0, block_rows).to(tl.int64)
    cols = tile_n * block_channels + tl.arange(0, block_channels).to(tl.int64)
    acc_dtype: tl.constexpr = tl.float16 if fp16_accumulation else tl.float32
    acc = tl.zeros((block_rows, block_channels), acc_dtype)
    for start in range(0, tl.cdiv(packed_width, block_reduction)):
        k = start * block_reduction + tl.arange(0, block_reduction).to(tl.int64)
        valid = k < packed_width
        grad = tl.load(
            grad_ptr + rows[:, None] * packed_width + k[None, :],
            mask=valid[None, :] & (rows[:, None] < num_rows),
            other=0.0,
        )
        w = tl.load(
            weight_ptr + k[:, None] * pair_size + cols[None, :],
            mask=valid[:, None] & (cols[None, :] < pair_size),
            other=0.0,
        )
        acc = _triangle_dot(grad, w, input_precision, fp16_accumulation, acc)
    tl.store(
        output_ptr + rows[:, None] * pair_size + cols[None, :],
        acc,
        mask=(rows[:, None] < num_rows) & (cols[None, :] < pair_size),
    )


@triton.jit
def _partial_sum_reduce(
    partials_ptr,
    out_ptr,
    num_splits,
    total_elements,
    round_dtype: tl.constexpr,
    fp16_accumulation: tl.constexpr,
    accumulate: tl.constexpr,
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

    if accumulate:
        prev = tl.load(out_ptr + columns, mask=col_mask, other=0.0).to(acc_dtype)
        reduced += prev
    if round_dtype is not None:
        result = reduced.to(round_dtype)
    else:
        result = reduced
    tl.store(out_ptr + columns, result, mask=col_mask)


@triton.jit
def _column_sum_partial(
    input_ptr,
    partials_ptr,
    num_rows,
    width,
    row_stride,
    num_partials,
    block_rows: tl.constexpr,
    block_columns: tl.constexpr,
) -> None:
    partition = tl.program_id(1)
    columns = tl.cast(tl.program_id(0), tl.int64) * block_columns + tl.arange(0, block_columns)
    column_mask = columns < width
    partial = tl.zeros((block_columns,), tl.float32)
    for block in range(partition, tl.cdiv(tl.cast(num_rows, tl.int64), block_rows), num_partials):
        rows = tl.cast(block, tl.int64) * block_rows + tl.arange(0, block_rows)
        values = tl.load(
            input_ptr + rows[:, None] * row_stride + columns[None, :],
            mask=(rows[:, None] < num_rows) & column_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        partial += tl.sum(values, axis=0)
    tl.store(partials_ptr + partition.to(tl.int64) * width + columns, partial, mask=column_mask)


@triton.jit
def _transpose_segmented_mask(
    mask_ptr,
    sample_row_offsets_ptr,
    output_ptr,
    num_groups,
    num_samples,
    positions,
    mask_prefix: tl.constexpr,
    mask_strides: tl.constexpr,
    negate_bits: tl.constexpr,
    num_programs: tl.constexpr,
    block_cells: tl.constexpr,
) -> None:
    tile_index = tl.program_id(0).to(tl.int64)
    last_end = tile_index * 0
    cell_start = tile_index * 0
    groups_i64 = tl.cast(num_groups, tl.int64)
    positions_i64 = tl.cast(positions, tl.int64)

    for sample in range(0, num_samples):
        row_start = tl.load(sample_row_offsets_ptr + sample).to(tl.int64)
        row_end = tl.load(sample_row_offsets_ptr + sample + 1).to(tl.int64)
        size = row_end - row_start
        sample_cells = size * size
        tiles_per_sample = tl.cdiv(sample_cells, block_cells)
        problem_end = last_end + groups_i64 * tiles_per_sample

        while tile_index >= last_end and tile_index < problem_end:
            local_tile = tile_index - last_end
            group = local_tile // tiles_per_sample
            cell_tile = local_tile - group * tiles_per_sample
            local_cells = cell_tile * block_cells + tl.arange(0, block_cells).to(tl.int64)
            valid = local_cells < sample_cells
            row = local_cells // size
            col = local_cells - row * size
            src_pos = cell_start + col * size + row
            dst_pos = cell_start + local_cells
            if len(mask_strides) != 0:
                rem = group
                src_offset = src_pos * mask_strides[-1]
                for axis in tl.static_range(len(mask_prefix) - 1, -1, -1):
                    src_offset += (rem % mask_prefix[axis]) * mask_strides[axis]
                    rem //= mask_prefix[axis]
            else:
                src_offset = group * positions_i64 + src_pos
            val = tl.load(mask_ptr + src_offset, mask=valid, other=0)
            if negate_bits:
                val = negate_float_bits(val)
            tl.store(output_ptr + group * positions_i64 + dst_pos, val, mask=valid)
            tile_index += num_programs

        last_end = problem_end
        cell_start += sample_cells
