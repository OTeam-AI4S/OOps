# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import triton
import triton.language as tl

from oops.core.triton import negate_float_bits, paged_program_id, round_tf32

# Eight half-precision elements fill one 16-byte vector.
FACTOR_ALIGNMENT = 8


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
    source_desc=None,
    weight_desc=None,
    origin=None,
):
    acc_dtype: tl.constexpr = tl.float16 if fp16_accumulation else tl.float32
    accumulator = tl.zeros((rows.shape[0], channels.shape[0]), acc_dtype)
    for start in range(0, tl.cdiv(tl.cast(reduction, tl.int64), block_reduction)):
        if source_desc is not None:
            row, column = origin
            offset = (start * block_reduction).to(tl.int32)
            activation = source_desc.load([row, offset])
            if weight_column_major:
                weight = weight_desc.load([offset, column])
            else:
                weight = tl.trans(weight_desc.load([column, offset]))
        else:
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
    source_desc=None,
    weight_desc=None,
    origin=None,
):
    acc_dtype: tl.constexpr = tl.float16 if fp16_accumulation else tl.float32
    value = tl.zeros((rows.shape[0], channels.shape[0]), acc_dtype)
    gate = tl.zeros((rows.shape[0], channels.shape[0]), acc_dtype)
    for start in range(0, tl.cdiv(tl.cast(reduction, tl.int64), block_reduction)):
        k = start * block_reduction + tl.arange(0, block_reduction)
        k_mask = k < reduction
        if source_desc is not None:
            activation = source_desc.load([origin[0], (start * block_reduction).to(tl.int32)])
        else:
            activation = tl.load(
                activation_ptr + rows[:, None] * reduction + k[None, :],
                mask=row_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
        if weight_desc is not None:
            offset = (start * block_reduction).to(tl.int32)
            value_weight = tl.trans(weight_desc.load([origin[1], offset]))
            gate_weight = tl.trans(weight_desc.load([origin[2], offset]))
        else:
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
def _wave_rows(rows, layout):
    if layout is not None:
        width, pitch = layout
        rows = (rows // width) * pitch + (rows % width)
    return rows


@triton.jit
def _copy_projection_rows(
    source_ptr,
    target_ptr,
    rows,
    width,
    source_stride,
    target_stride,
    column_tiles,
    block_rows: tl.constexpr,
    block_columns: tl.constexpr,
    source_map=None,
    target_map=None,
    source_layout=None,
    program_start=None,
) -> None:
    program = paged_program_id(program_start)
    row = program // column_tiles * block_rows + tl.arange(0, block_rows)
    column = program % column_tiles * block_columns + tl.arange(0, block_columns)
    live = (row[:, None] < rows) & (column[None, :] < width)
    src = column if source_map is None else tl.load(source_map + column, mask=column < width, other=0)
    dst = column if target_map is None else tl.load(target_map + column, mask=column < width, other=0)
    src_row = _wave_rows(row, source_layout)
    tile = tl.load(source_ptr + src_row[:, None] * source_stride + src[None, :], mask=live, other=0)
    tl.store(target_ptr + row[:, None] * target_stride + dst[None, :], tile, mask=live)


@triton.jit
def _factor_segment(offsets, segment, samples, alignment: tl.constexpr):
    sample = segment % samples
    size = tl.load(offsets + sample + 1) - tl.load(offsets + sample)
    return size, tl.cdiv(size, alignment) * alignment


@triton.jit
def _factor_positions(
    offsets, indices, samples, segments, block: tl.constexpr, alignment: tl.constexpr = FACTOR_ALIGNMENT
) -> None:
    tile = tl.program_id(0).to(tl.int64)
    start = tile * 0
    aligned = tile * 0
    for segment in range(segments):
        size, stride = _factor_segment(offsets, segment, samples, alignment)
        cells = size * size
        for i in range(tile * block, cells, tl.num_programs(0) * block):
            position = i + tl.arange(0, block)
            index = aligned + position // size * stride + position % size
            tl.store(indices + start + position, index, mask=position < cells)
        start += cells
        aligned += size * stride


@triton.jit
def _clear_factor_padding(
    left,
    right,
    offsets,
    samples,
    segments,
    pitch,
    hidden,
    block: tl.constexpr,
    alignment: tl.constexpr = FACTOR_ALIGNMENT,
) -> None:
    tile = tl.program_id(0).to(tl.int64)
    start = tile * 0
    for segment in range(segments):
        size, stride = _factor_segment(offsets, segment, samples, alignment)
        if stride != size:
            tail = size + tl.arange(0, alignment)
            for i in range(tile * block, hidden * size, tl.num_programs(0) * block):
                row = i + tl.arange(0, block)
                base = start + row // size * pitch + row % size * stride
                index = base[:, None] + tail[None, :]
                live = (row[:, None] < hidden * size) & (tail[None, :] < stride)
                tl.store(left + index, 0.0, mask=live)
                tl.store(right + index, 0.0, mask=live)
        start += size * stride


@triton.jit
def _pair_rows(physical_rows, num_positions, row_layout):
    pitch = tl.cast(num_positions, tl.int64)
    rows = physical_rows
    if row_layout is not None:
        width, stride = row_layout
        pitch = (pitch // width) * stride
        key = physical_rows % stride
        rows = (physical_rows // stride) * width + key
        live = (physical_rows < pitch) & (key < width)
    else:
        live = physical_rows < pitch
    return rows, live, pitch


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
    pair_desc,
    weight_desc,
    group_rows: tl.constexpr,
    input_precision: tl.constexpr,
    fp16_accumulation: tl.constexpr,
    mask_prefix: tl.constexpr,
    mask_strides: tl.constexpr,
    share_activation: tl.constexpr = False,
    channel_major: tl.constexpr = True,
    row_layout=None,
    packed_layout=None,
    linear_ptr=None,
    program_start=None,
) -> None:
    program = _logical_program(program_start)
    factor_count: tl.constexpr = (1 if need_left else 0) + (1 if need_right else 0)
    if program_start is not None:
        channel_blocks = tl.cast(channel_blocks, tl.int64)
    combo = program % (factor_count * channel_blocks)
    block = program // (factor_count * channel_blocks)
    if weight_desc is not None:
        block, combo = _swizzle_tile_2d(program, num_groups * row_blocks, factor_count * channel_blocks, group_rows)
    physical_factor = combo // channel_blocks
    factor = physical_factor if need_left else 1
    group = block // row_blocks
    channels = tl.cast(combo % channel_blocks, tl.int64) * block_channels + tl.arange(0, block_channels)
    if pair_desc is not None and row_layout is not None:
        width, stride = row_layout
        tiles_per_row = tl.cdiv(width, block_rows)
        line = ((block % row_blocks) // tiles_per_row).to(tl.int64)
        offset = ((block % row_blocks) % tiles_per_row).to(tl.int64) * block_rows
        local = offset + tl.arange(0, block_rows)
        pitch = tl.cast(num_positions, tl.int64) // width * stride
        physical_rows = tl.where(local < stride, line * stride + local, pitch)
        rows = line * width + local
        row_mask = local < width
        row = (group * num_positions + line * width + offset).to(tl.int32)
    else:
        physical_rows = (block % row_blocks).to(tl.int64) * block_rows + tl.arange(0, block_rows)
        rows, row_mask, pitch = _pair_rows(physical_rows, num_positions, row_layout)
        row = (group * num_positions + (block % row_blocks) * block_rows).to(tl.int32)
    channel_mask = channels < hidden_size
    pair_rows = pair_ptr + group.to(tl.int64) * num_positions * pair_size
    if factor == 0:
        value_weight_ptr = left_value_weight_ptr
        gate_weight_ptr = left_gate_weight_ptr
    else:
        value_weight_ptr = right_value_weight_ptr
        gate_weight_ptr = right_gate_weight_ptr
    if share_activation:
        column = (2 * factor * hidden_size + (combo % channel_blocks) * block_channels).to(tl.int32)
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
            source_desc=pair_desc,
            weight_desc=weight_desc,
            origin=(row, column, (column + hidden_size).to(tl.int32)),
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
    if linear_ptr is not None:
        slot = (group.to(tl.int64) * num_positions + rows) * (4 * tl.cast(hidden_size, tl.int64))
        index = slot[:, None] + 2 * tl.cast(factor, tl.int64) * hidden_size + channels[None, :]
        live = row_mask[:, None] & channel_mask[None, :]
        tl.store(linear_ptr + index, value, mask=live)
        tl.store(linear_ptr + index + hidden_size, gate, mask=live)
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
    if packed_layout is not None:
        mapping, aligned_pitch = packed_layout
        pitch = tl.cast(aligned_pitch, tl.int64)
        physical_rows = tl.load(mapping + rows, mask=row_mask, other=pitch)
    factor_rows = factor_ptr + group.to(tl.int64) * hidden_size * pitch
    if channel_major:
        if row_layout is not None:
            # The contraction reads complete vectors, including the row tail.
            result = tl.where(row_mask[:, None], result, 0.0)
        tl.store(
            factor_rows + channels[:, None].to(tl.int64) * pitch + physical_rows[None, :],
            tl.trans(result),
            mask=channel_mask[:, None] & (physical_rows < pitch)[None, :],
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
    pair_desc,
    weight_desc,
    group_rows: tl.constexpr,
    input_precision: tl.constexpr,
    fp16_accumulation: tl.constexpr,
    mask_prefix: tl.constexpr,
    mask_strides: tl.constexpr,
    share_activation: tl.constexpr = False,
    channel_major: tl.constexpr = True,
    row_layout=None,
    packed_layout=None,
    linear_ptr=None,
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
    if weight_desc is not None:
        block, combo = _swizzle_tile_2d(program, num_groups * row_blocks, factor_count * channel_blocks, group_rows)
    physical_factor = combo // channel_blocks
    factor = physical_factor if need_left else 1
    group = block // row_blocks
    physical_rows = (block % row_blocks).to(tl.int64) * block_rows + tl.arange(0, block_rows)
    channels = tl.cast(combo % channel_blocks, tl.int64) * block_channels + tl.arange(0, block_channels)
    rows, row_mask, pitch = _pair_rows(physical_rows, num_positions, row_layout)
    channel_mask = channels < hidden_size
    tile_mask = row_mask[:, None] & channel_mask[None, :]
    if linear_ptr is not None:
        slot = (group.to(tl.int64) * num_positions + rows) * (4 * tl.cast(hidden_size, tl.int64))
        index = slot[:, None] + 2 * tl.cast(factor, tl.int64) * hidden_size + channels[None, :]
        value = tl.load(linear_ptr + index, mask=tile_mask, other=0.0)
        gate = tl.load(linear_ptr + index + hidden_size, mask=tile_mask, other=0.0)
    else:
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
            row = (group * num_positions + (block % row_blocks) * block_rows).to(tl.int32)
            column = (2 * factor * hidden_size + (combo % channel_blocks) * block_channels).to(tl.int32)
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
                source_desc=pair_desc,
                weight_desc=weight_desc,
                origin=(row, column, (column + hidden_size).to(tl.int32)),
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
    if packed_layout is not None:
        mapping, aligned_pitch = packed_layout
        pitch = tl.cast(aligned_pitch, tl.int64)
        physical_rows = tl.load(mapping + rows, mask=row_mask, other=pitch)
    grad_rows = grad_factor_ptr + group.to(tl.int64) * hidden_size * pitch
    if channel_major:
        grad_factor = tl.trans(
            tl.load(
                grad_rows + channels[:, None].to(tl.int64) * pitch + physical_rows[None, :],
                mask=channel_mask[:, None] & (physical_rows < pitch)[None, :],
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
    row_layout=None,
    channel_stride=None,
    program_start=None,
) -> None:
    program = _logical_program(program_start)
    group = program // row_blocks
    physical_rows = (program % row_blocks).to(tl.int64) * block_rows + tl.arange(0, block_rows)
    channels = tl.arange(0, block_channels)
    rows, live, pitch = _pair_rows(physical_rows, num_positions, row_layout)
    row_mask = physical_rows < pitch
    source_pitch = pitch if channel_stride is None else tl.cast(channel_stride, tl.int64)
    row_offsets = group.to(tl.int64) * hidden_size * source_pitch + physical_rows
    value, valid = _read_channel_major_tile(input_ptr, row_offsets, row_mask, channels, hidden_size, source_pitch)
    count = block_channels if tiled_hidden else hidden_size
    mean = tl.sum(value, axis=0) / count
    centered = tl.where(valid, value - mean[None, :], 0.0)
    variance = tl.sum(centered * centered, axis=0) / count
    if tiled_hidden:
        hidden_end = tl.cast(hidden_size, tl.int64)
        for start in range(block_channels, hidden_end, block_channels):
            tile_channels = start + channels
            tile, tile_mask = _read_channel_major_tile(
                input_ptr, row_offsets, row_mask, tile_channels, hidden_size, source_pitch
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
        norm_offsets = (group.to(tl.int64) * num_positions + rows) * hidden_size
        _store_normalized_tile(
            normalized_ptr,
            weight_ptr,
            bias_ptr,
            norm_offsets,
            channels,
            channels < hidden_size,
            valid & live[None, :],
            centered,
            rstd,
        )
        if tiled_hidden:
            for start in range(block_channels, hidden_end, block_channels):
                tile_channels = start + channels
                tile, tile_mask = _read_channel_major_tile(
                    input_ptr, row_offsets, row_mask, tile_channels, hidden_size, source_pitch
                )
                _store_normalized_tile(
                    normalized_ptr,
                    weight_ptr,
                    bias_ptr,
                    norm_offsets,
                    tile_channels,
                    tile_channels < hidden_size,
                    tile_mask & live[None, :],
                    tile - mean[None, :],
                    rstd,
                )
    if write_statistics:
        tl.store(mean_ptr + group.to(tl.int64) * num_positions + rows, mean, mask=live)
        tl.store(rstd_ptr + group.to(tl.int64) * num_positions + rows, rstd, mask=live)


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
    num_groups,
    normalized_desc,
    pair_desc,
    output_desc,
    gate_desc,
    group_rows: tl.constexpr,
    input_precision: tl.constexpr,
    fp16_accumulation: tl.constexpr,
    packed_cells=None,
    packed_samples=None,
    program_start=None,
) -> None:
    program = _logical_program(program_start)
    block = program // channel_blocks
    channel = program % channel_blocks
    if pair_desc is not None:
        block, channel = _swizzle_tile_2d(program, num_groups * row_blocks, channel_blocks, group_rows)
    group = block // row_blocks
    row_start = (block % row_blocks).to(tl.int64) * block_rows
    origin = ((group * num_positions + row_start).to(tl.int32), (channel * block_channels).to(tl.int32))
    row_offsets = tl.arange(0, block_rows)
    rows = row_start + row_offsets
    channels = tl.cast(channel, tl.int64) * block_channels + tl.arange(0, block_channels)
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
        source_desc=normalized_desc,
        weight_desc=output_desc,
        origin=origin,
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
        source_desc=pair_desc,
        weight_desc=gate_desc,
        origin=origin,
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
    num_groups,
    normalized_desc,
    pair_desc,
    output_desc,
    gate_desc,
    group_rows: tl.constexpr,
    input_precision: tl.constexpr,
    fp16_accumulation: tl.constexpr,
    upstream_is_scalar: tl.constexpr,
    upstream_strides=None,
    upstream_start=None,
    packed_cells=None,
    packed_samples=None,
    program_start=None,
) -> None:
    program = _logical_program(program_start)
    block = program // channel_blocks
    channel = program % channel_blocks
    if pair_desc is not None:
        block, channel = _swizzle_tile_2d(program, num_groups * row_blocks, channel_blocks, group_rows)
    group = block // row_blocks
    row_start = (block % row_blocks).to(tl.int64) * block_rows
    origin = ((group * num_positions + row_start).to(tl.int32), (channel * block_channels).to(tl.int32))
    row_offsets = tl.arange(0, block_rows)
    rows = row_start + row_offsets
    channels = tl.cast(channel, tl.int64) * block_channels + tl.arange(0, block_channels)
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
            source_desc=normalized_desc,
            weight_desc=output_desc,
            origin=origin,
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
        source_desc=pair_desc,
        weight_desc=gate_desc,
        origin=origin,
    )
    if need_grad_gate:
        value = _add_bias(value, output_bias_ptr, channels, channel_mask, has_output_bias)
    gate = _add_bias(gate, output_gate_bias_ptr, channels, channel_mask, has_output_gate_bias)
    positions = (group.to(tl.int64) * num_positions + rows)[:, None]
    if upstream_is_scalar:
        upstream = tl.where(tile_mask, tl.load(upstream_ptr).to(tl.float32), 0.0)
    else:
        # A packed slab writes local gradients but reads from the original prefix layout.
        first = group.to(tl.int64) * num_positions + row_start
        if upstream_start is not None:
            first += tl.cast(upstream_start, tl.int64)
        grad_rows = _output_rows(first, row_offsets, packed_cells, packed_samples)
        row_stride, channel_stride = (pair_size, 1) if upstream_strides is None else upstream_strides
        offsets = grad_rows[:, None] * row_stride + channels[None, :] * channel_stride
        upstream = tl.load(upstream_ptr + offsets, mask=tile_mask, other=0.0).to(tl.float32)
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
    channel_stride=None,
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
    for tile in range(program.to(tl.int64), tl.cast(wave_blocks, tl.int64), num_programs):
        block = tile if block_start is None else tile + tl.cast(block_start, tl.int64)
        group = block // row_blocks
        grad_rows = (block % row_blocks) * block_rows + tl.arange(0, block_rows)
        rows, row_mask, grad_pitch = _pair_rows(grad_rows, num_positions, row_layout)
        positions = group * num_positions + rows
        projected_rows = positions if row_start is None else positions - tl.cast(row_start, tl.int64)
        grad_inputs = (projected_ptr, projected_rows, row_mask)
        grad_normalized = _read_output_norm_gradient(*grad_inputs, hidden, hidden_mask, projected_stride)
        if need_grad_combined or need_norm_weight:
            mean = tl.load(mean_ptr + positions, mask=row_mask, other=0.0)
            rstd = tl.load(rstd_ptr + positions, mask=row_mask, other=0.0)
            plane_pitch = grad_pitch if channel_stride is None else tl.cast(channel_stride, tl.int64)
            bases = group * hidden_size * plane_pitch + grad_rows
            norm_inputs = (combined_ptr, bases, grad_rows < grad_pitch)
            norm_options = (mean, rstd, plane_pitch)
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
            if row_layout is not None:
                grad_combined = tl.where(row_mask[:, None], grad_combined, 0.0)
            grad_offsets = bases[:, None] + hidden[None, :].to(tl.int64) * plane_pitch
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
                    if row_layout is not None:
                        update = tl.where(row_mask[:, None], update, 0.0)
                    grad_offsets = bases[:, None] + tile_hidden[None, :].to(tl.int64) * plane_pitch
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
    base,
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
    rectangle=None,
) -> None:
    if rectangle is None:
        row_extent, column_extent, output_stride = size, size, stride
    else:
        row_extent, column_extent, output_stride = rectangle
    row_mask = rows < row_extent
    column_mask = columns < column_extent
    vector_columns = columns < output_stride
    acc_dtype: tl.constexpr = tl.float16 if fp16_accumulation else tl.float32
    accumulator = tl.zeros((block_rows, block_columns), dtype=acc_dtype)
    for reduction_start in range(0, size, block_reduction):
        reduction = reduction_start + tl.arange(0, block_reduction).to(tl.int64)
        reduction_mask = reduction < size
        vector_reduction = reduction < stride
        if transpose_left:
            left_offsets = reduction[None, :] * stride + rows[:, None]
            left_mask = (rows < stride)[:, None] & reduction_mask[None, :]
        else:
            left_offsets = rows[:, None] * stride + reduction[None, :]
            left_mask = row_mask[:, None] & vector_reduction[None, :]
        if transpose_right:
            right_offsets = columns[None, :] * stride + reduction[:, None]
            right_mask = vector_reduction[:, None] & column_mask[None, :]
        else:
            right_offsets = reduction[:, None] * output_stride + columns[None, :]
            right_mask = reduction_mask[:, None] & vector_columns[None, :]
        left = tl.load(left_ptr + base + left_offsets, mask=left_mask, other=0.0)
        right = tl.load(right_ptr + base + right_offsets, mask=right_mask, other=0.0)
        accumulator = _triangle_dot(left, right, input_precision, fp16_accumulation, accumulator)
    tl.store(
        output_ptr + base + rows[:, None] * output_stride + columns[None, :],
        tl.where(column_mask[None, :], accumulator, 0.0),
        mask=row_mask[:, None] & vector_columns[None, :],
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
    wave_layout=None,
    alignment: tl.constexpr = FACTOR_ALIGNMENT,
    program_start=None,
) -> None:
    if not has_offsets:
        program = paged_program_id(program_start)
        size = tl.cast(num_tokens, tl.int64)
        if wave_layout is None:
            num_row_tiles = tl.cdiv(size, block_rows)
            num_column_tiles = tl.cdiv(size, block_columns)
        else:
            num_row_tiles = tl.cdiv(tl.cast(wave_layout[0], tl.int64), block_rows)
            num_column_tiles = tl.cdiv(tl.cast(wave_layout[1], tl.int64), block_columns)
        tiles_per_matrix = num_row_tiles * num_column_tiles
        matrix_id = program // tiles_per_matrix
        matrix_tile = program - matrix_id * tiles_per_matrix
        row_tile, column_tile = _swizzle_tile_2d(matrix_tile, num_row_tiles, num_column_tiles)
        rows = row_tile * block_rows + tl.arange(0, block_rows).to(tl.int64)
        columns = column_tile * block_columns + tl.arange(0, block_columns).to(tl.int64)
        stride = size if input_stride is None else tl.cast(input_stride, tl.int64)
        if wave_layout is None:
            base = matrix_id * size * stride
            rectangle = None
        else:
            m, n, output_stride, left_positions, right_positions = wave_layout
            left_ptr += matrix_id * left_positions
            right_ptr += matrix_id * right_positions
            output_ptr += matrix_id * m * output_stride
            rectangle = (m, n, output_stride)
            base = 0
        _triangle_gemm_tile(
            left_ptr,
            right_ptr,
            output_ptr,
            base,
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
            rectangle=rectangle,
        )
    else:
        tile_index = tl.program_id(0).to(tl.int64)
        last_problem_end = tile_index * 0
        cell_start = tile_index * 0
        total_positions = tl.cast(total_positions, tl.int64)
        hidden_size = tl.cast(hidden_size, tl.int64)

        for segment in range(0, num_tokens):
            size, stride = _factor_segment(sample_row_offsets_ptr, segment, num_samples, alignment)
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
                    tl.multiple_of(channel_base, alignment),
                    tl.multiple_of(stride, alignment),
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
            cell_start += size * stride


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
    grad_desc=None,
    weight_desc=None,
    program_start=None,
    output_layout=None,
) -> None:
    local = paged_program_id(program_start)
    tiles_n = tl.cdiv(pair_size, block_channels)
    group_rows: tl.constexpr = 1 if grad_desc is not None else 8
    tile_m, tile_n = tl.swizzle2d(local // tiles_n, local % tiles_n, tl.cdiv(num_rows, block_rows), tiles_n, group_rows)
    rows = tile_m * block_rows + tl.arange(0, block_rows).to(tl.int64)
    cols = tile_n * block_channels + tl.arange(0, block_channels).to(tl.int64)
    acc = _rows_dot_weight(
        grad_ptr,
        packed_width,
        1,
        weight_ptr,
        rows,
        rows < num_rows,
        cols,
        cols < pair_size,
        packed_width,
        block_reduction,
        input_precision,
        fp16_accumulation,
        pair_size,
        grad_desc is None,
        source_desc=grad_desc,
        weight_desc=weight_desc,
        origin=((tile_m * block_rows).to(tl.int32), (tile_n * block_channels).to(tl.int32)),
    )
    target_rows = _wave_rows(rows, output_layout)
    tl.store(
        output_ptr + target_rows[:, None] * pair_size + cols[None, :],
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
