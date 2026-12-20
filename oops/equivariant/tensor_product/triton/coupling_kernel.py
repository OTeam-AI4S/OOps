# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import triton
import triton.language as tl

from oops.core.triton import negate_float_bits

MODE_UUU = tl.constexpr(0)
MODE_UVU = tl.constexpr(1)
MODE_UVUV = tl.constexpr(2)
MODE_UVW = tl.constexpr(3)
MODE_UUW = tl.constexpr(4)


@triton.jit
def _accumulate_gradient(pointer, value, mask):
    # Gradients are consumed only after the kernel completes. Keep the
    # mask independent of the value so adjacent lanes can issue reductions.
    tl.atomic_add(pointer, value, mask=mask, sem="relaxed")


@triton.jit
def _pair_component(values, component):
    channels: tl.constexpr = values.shape[0]
    indices = tl.full((channels, 1), component, dtype=tl.int32)
    return tl.reshape(tl.gather(values, indices, axis=1), (channels,))


@triton.jit
def _load_operand(pointer, active, NEGATE: tl.constexpr, work: tl.constexpr):
    value = tl.load(pointer, mask=active, other=0.0)
    if NEGATE:
        value = tl.where(active, negate_float_bits(value), 0.0)
    return value.to(work)


@triton.jit
def _load_scalar(pointer, NEGATE: tl.constexpr, work: tl.constexpr):
    value = tl.load(pointer)
    if NEGATE:
        value = negate_float_bits(value)
    return value.to(work)


@triton.jit(
    do_not_specialize=(
        "batches",
        "left_batch_stride",
        "right_batch_stride",
        "weights_batch_stride",
        "scale",
    ),
)
def _coupling_forward(
    left,
    right,
    coefficients,
    weights,
    output,
    batches,
    left_channels: tl.constexpr,
    right_channels: tl.constexpr,
    output_channels: tl.constexpr,
    left_batch_stride,
    left_channel_stride,
    left_dim_stride,
    right_batch_stride,
    right_channel_stride,
    right_dim_stride,
    coeff_left_stride,
    coeff_right_stride,
    coeff_out_stride,
    weights_batch_stride,
    weights_left_stride,
    weights_right_stride,
    weights_output_stride,
    left_dim: tl.constexpr,
    right_dim: tl.constexpr,
    output_dim: tl.constexpr,
    scale: tl.float64,
    MODE: tl.constexpr,
    DOUBLE: tl.constexpr,
    NEGATE_LEFT: tl.constexpr,
    NEGATE_RIGHT: tl.constexpr,
    NEGATE_COEFFICIENTS: tl.constexpr,
    NEGATE_WEIGHTS: tl.constexpr,
    HAS_WEIGHTS: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    BLOCK_PRIMARY: tl.constexpr,
    BLOCK_PAIRS: tl.constexpr,
    BLOCK_OUTPUT_DIM: tl.constexpr,
) -> None:
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    scale_val = tl.cast(scale, work)
    output_dim_base = tl.arange(0, BLOCK_OUTPUT_DIM)
    output_dim_tiles = tl.cdiv(output_dim, BLOCK_OUTPUT_DIM)
    program = tl.program_id(0).to(tl.int64)
    num_programs = tl.num_programs(0).to(tl.int64)

    if MODE == MODE_UUU:
        total_rows_64 = tl.cast(batches, tl.int64) * tl.cast(left_channels, tl.int64)
        channels_64 = tl.cast(left_channels, tl.int64)
        row_base = tl.arange(0, BLOCK_PRIMARY).to(tl.int64)
        row_tiles = tl.cdiv(total_rows_64, BLOCK_PRIMARY)
        total_tiles = row_tiles * output_dim_tiles

        for tile in range(program, total_tiles, num_programs):
            row_tile = tile // output_dim_tiles
            out_dim_tile = tile % output_dim_tiles
            output_dim_offsets = out_dim_tile * BLOCK_OUTPUT_DIM + output_dim_base
            active_output_dim = output_dim_offsets < output_dim

            row_offsets = row_tile * BLOCK_PRIMARY + row_base
            active = row_offsets < total_rows_64
            batch_index = row_offsets // channels_64
            channel_index = row_offsets % channels_64
            left_row = left + batch_index * left_batch_stride + channel_index * left_channel_stride
            right_row = right + batch_index * right_batch_stride + channel_index * right_channel_stride

            output_accum = tl.zeros((BLOCK_PRIMARY, BLOCK_OUTPUT_DIM), dtype=work)
            left_axis = 0
            while left_axis < left_dim:
                left_value = _load_operand(left_row + left_axis * left_dim_stride, active, NEGATE_LEFT, work)
                projected = tl.zeros((BLOCK_PRIMARY, BLOCK_OUTPUT_DIM), dtype=work)
                right_axis = 0
                while right_axis < right_dim:
                    right_value = _load_operand(right_row + right_axis * right_dim_stride, active, NEGATE_RIGHT, work)
                    coefficient_value = _load_operand(
                        coefficients
                        + left_axis * coeff_left_stride
                        + right_axis * coeff_right_stride
                        + output_dim_offsets * coeff_out_stride,
                        active_output_dim,
                        NEGATE_COEFFICIENTS,
                        work,
                    )
                    projected += right_value[:, None] * coefficient_value[None, :]
                    right_axis += 1
                output_accum += left_value[:, None] * projected
                left_axis += 1

            output_accum = output_accum * scale_val
            if HAS_WEIGHTS:
                weight_value = _load_operand(
                    weights + batch_index * weights_batch_stride + channel_index * weights_left_stride,
                    active,
                    NEGATE_WEIGHTS,
                    work,
                )
                output_accum = output_accum * weight_value[:, None]
            tl.store(
                output + row_offsets[:, None] * output_dim + output_dim_offsets[None, :],
                output_accum,
                mask=active[:, None] & active_output_dim[None, :],
            )

    if MODE == MODE_UVU:
        channel_tiles = tl.cdiv(left_channels, BLOCK_PRIMARY)
        total_tiles = tl.cast(batches, tl.int64) * channel_tiles * output_dim_tiles
        channel_base = tl.arange(0, BLOCK_PRIMARY)

        for tile in range(program, total_tiles, num_programs):
            base_tile = tile // output_dim_tiles
            out_dim_tile = tile % output_dim_tiles
            output_dim_offsets = out_dim_tile * BLOCK_OUTPUT_DIM + output_dim_base
            active_output_dim = output_dim_offsets < output_dim

            batch_index = base_tile // channel_tiles
            channel_tile = base_tile % channel_tiles
            channel_offsets = channel_tile * BLOCK_PRIMARY + channel_base
            active = channel_offsets < left_channels
            left_row = left + batch_index * left_batch_stride + channel_offsets * left_channel_stride
            right_batch = right + batch_index * right_batch_stride

            output_accum = tl.zeros((BLOCK_PRIMARY, BLOCK_OUTPUT_DIM), dtype=work)
            if right_channels == 1:
                left_axis = 0
                while left_axis < left_dim:
                    projected_single = tl.zeros((BLOCK_OUTPUT_DIM,), dtype=work)
                    right_axis = 0
                    while right_axis < right_dim:
                        right_value = _load_scalar(right_batch + right_axis * right_dim_stride, NEGATE_RIGHT, work)
                        coefficient_value = _load_operand(
                            coefficients
                            + left_axis * coeff_left_stride
                            + right_axis * coeff_right_stride
                            + output_dim_offsets * coeff_out_stride,
                            active_output_dim,
                            NEGATE_COEFFICIENTS,
                            work,
                        )
                        projected_single += right_value * coefficient_value
                        right_axis += 1
                    left_value = _load_operand(left_row + left_axis * left_dim_stride, active, NEGATE_LEFT, work)
                    output_accum += left_value[:, None] * projected_single[None, :]
                    left_axis += 1
                output_accum = output_accum * scale_val
                if HAS_WEIGHTS:
                    weight_value = _load_operand(
                        weights + batch_index * weights_batch_stride + channel_offsets * weights_left_stride,
                        active,
                        NEGATE_WEIGHTS,
                        work,
                    )
                    output_accum = output_accum * weight_value[:, None]
            else:
                weights_row = (
                    weights + batch_index * weights_batch_stride + channel_offsets * weights_left_stride
                    if HAS_WEIGHTS
                    else weights
                )
                right_axis = 0
                while right_axis < right_dim:
                    projected_right = tl.zeros((BLOCK_PRIMARY,), dtype=work)
                    right_channel = 0
                    while right_channel < right_channels:
                        right_value = _load_scalar(
                            right_batch + right_channel * right_channel_stride + right_axis * right_dim_stride,
                            NEGATE_RIGHT,
                            work,
                        )
                        if HAS_WEIGHTS:
                            weight_value = _load_operand(
                                weights_row + right_channel * weights_right_stride,
                                active,
                                NEGATE_WEIGHTS,
                                work,
                            )
                            projected_right += weight_value * right_value
                        else:
                            projected_right += right_value
                        right_channel += 1
                    left_axis = 0
                    while left_axis < left_dim:
                        left_value = _load_operand(left_row + left_axis * left_dim_stride, active, NEGATE_LEFT, work)
                        coefficient_value = _load_operand(
                            coefficients
                            + left_axis * coeff_left_stride
                            + right_axis * coeff_right_stride
                            + output_dim_offsets * coeff_out_stride,
                            active_output_dim,
                            NEGATE_COEFFICIENTS,
                            work,
                        )
                        output_accum += (left_value * projected_right)[:, None] * coefficient_value[None, :]
                        left_axis += 1
                    right_axis += 1
                output_accum = output_accum * scale_val

            output_offset = (batch_index * left_channels + channel_offsets[:, None]) * output_dim + output_dim_offsets[
                None, :
            ]
            tl.store(output + output_offset, output_accum, mask=active[:, None] & active_output_dim[None, :])

    if MODE == MODE_UVUV:
        channel_tiles = tl.cdiv(left_channels, BLOCK_PRIMARY)
        total_tiles = tl.cast(batches, tl.int64) * channel_tiles * output_dim_tiles
        channel_base = tl.arange(0, BLOCK_PRIMARY)

        for tile in range(program, total_tiles, num_programs):
            base_tile = tile // output_dim_tiles
            out_dim_tile = tile % output_dim_tiles
            output_dim_offsets = out_dim_tile * BLOCK_OUTPUT_DIM + output_dim_base
            active_output_dim = output_dim_offsets < output_dim

            batch_index = base_tile // channel_tiles
            channel_tile = base_tile % channel_tiles
            channel_offsets = channel_tile * BLOCK_PRIMARY + channel_base
            active = channel_offsets < left_channels
            left_row = left + batch_index * left_batch_stride + channel_offsets * left_channel_stride
            right_batch = right + batch_index * right_batch_stride
            weights_row = (
                weights + batch_index * weights_batch_stride + channel_offsets * weights_left_stride
                if HAS_WEIGHTS
                else weights
            )

            right_channel = 0
            while right_channel < right_channels:
                output_accum = tl.zeros((BLOCK_PRIMARY, BLOCK_OUTPUT_DIM), dtype=work)
                left_axis = 0
                while left_axis < left_dim:
                    projected_single = tl.zeros((BLOCK_OUTPUT_DIM,), dtype=work)
                    right_axis = 0
                    while right_axis < right_dim:
                        right_value = _load_scalar(
                            right_batch + right_channel * right_channel_stride + right_axis * right_dim_stride,
                            NEGATE_RIGHT,
                            work,
                        )
                        coefficient_value = _load_operand(
                            coefficients
                            + left_axis * coeff_left_stride
                            + right_axis * coeff_right_stride
                            + output_dim_offsets * coeff_out_stride,
                            active_output_dim,
                            NEGATE_COEFFICIENTS,
                            work,
                        )
                        projected_single += right_value * coefficient_value
                        right_axis += 1
                    left_value = _load_operand(left_row + left_axis * left_dim_stride, active, NEGATE_LEFT, work)
                    output_accum += left_value[:, None] * projected_single[None, :]
                    left_axis += 1
                output_accum = output_accum * scale_val
                if HAS_WEIGHTS:
                    weight_value = _load_operand(
                        weights_row + right_channel * weights_right_stride,
                        active,
                        NEGATE_WEIGHTS,
                        work,
                    )
                    output_accum = output_accum * weight_value[:, None]
                output_offset = (
                    (batch_index * left_channels + channel_offsets[:, None]) * right_channels + right_channel
                ) * output_dim + output_dim_offsets[None, :]
                tl.store(output + output_offset, output_accum, mask=active[:, None] & active_output_dim[None, :])
                right_channel += 1

    if MODE == MODE_UVW or MODE == MODE_UUW:
        PAIRWISE: tl.constexpr = MODE == MODE_UVW
        pair_channels = left_channels * right_channels if PAIRWISE else left_channels
        output_tiles = tl.cdiv(output_channels, BLOCK_PRIMARY)
        total_tiles = tl.cast(batches, tl.int64) * output_tiles * output_dim_tiles
        pair_base = tl.arange(0, BLOCK_PAIRS)
        output_channel_base = tl.arange(0, BLOCK_PRIMARY)

        for tile in range(program, total_tiles, num_programs):
            base_tile = tile // output_dim_tiles
            out_dim_tile = tile % output_dim_tiles
            output_dim_offsets = out_dim_tile * BLOCK_OUTPUT_DIM + output_dim_base
            active_output_dim = output_dim_offsets < output_dim

            output_tile = base_tile % output_tiles
            batch_index = base_tile // output_tiles
            output_channel_offsets = output_tile * BLOCK_PRIMARY + output_channel_base
            active = output_channel_offsets < output_channels
            left_batch = left + batch_index * left_batch_stride
            right_batch = right + batch_index * right_batch_stride
            weights_batch = weights + batch_index * weights_batch_stride if HAS_WEIGHTS else weights

            if HAS_WEIGHTS:
                output_accum = tl.zeros((BLOCK_PRIMARY, BLOCK_OUTPUT_DIM), dtype=work)
            else:
                unweighted_accum = tl.zeros((BLOCK_OUTPUT_DIM,), dtype=work)

            pair_start = 0
            while pair_start < pair_channels:
                pair_offsets = pair_start + pair_base
                active_pairs = pair_offsets < pair_channels
                pair_couplings = tl.zeros((BLOCK_PAIRS, BLOCK_OUTPUT_DIM), dtype=work)

                if PAIRWISE:
                    left_channel = pair_offsets // right_channels
                    right_channel = pair_offsets % right_channels
                    weights_row_offsets = left_channel * weights_left_stride + right_channel * weights_right_stride
                else:
                    left_channel = pair_offsets
                    right_channel = pair_offsets
                    weights_row_offsets = left_channel * weights_left_stride

                left_axis = 0
                while left_axis < left_dim:
                    left_value = _load_operand(
                        left_batch + left_channel * left_channel_stride + left_axis * left_dim_stride,
                        active_pairs,
                        NEGATE_LEFT,
                        work,
                    )
                    projected_pairs = tl.zeros((BLOCK_PAIRS, BLOCK_OUTPUT_DIM), dtype=work)
                    right_axis = 0
                    while right_axis < right_dim:
                        right_value = _load_operand(
                            right_batch + right_channel * right_channel_stride + right_axis * right_dim_stride,
                            active_pairs,
                            NEGATE_RIGHT,
                            work,
                        )
                        coefficient_value = _load_operand(
                            coefficients
                            + left_axis * coeff_left_stride
                            + right_axis * coeff_right_stride
                            + output_dim_offsets * coeff_out_stride,
                            active_output_dim,
                            NEGATE_COEFFICIENTS,
                            work,
                        )
                        projected_pairs += right_value[:, None] * coefficient_value[None, :]
                        right_axis += 1
                    pair_couplings += left_value[:, None] * projected_pairs
                    left_axis += 1

                if HAS_WEIGHTS:
                    weight_tile = _load_operand(
                        weights_batch
                        + weights_row_offsets[:, None]
                        + output_channel_offsets[None, :] * weights_output_stride,
                        active_pairs[:, None] & active[None, :],
                        NEGATE_WEIGHTS,
                        work,
                    )
                    if DOUBLE:
                        output_accum += tl.sum(weight_tile[:, :, None] * pair_couplings[:, None, :], axis=0)
                    else:
                        output_accum = tl.dot(
                            tl.trans(weight_tile),
                            pair_couplings,
                            output_accum,
                            input_precision=INPUT_PRECISION,
                            out_dtype=tl.float32,
                        )
                else:
                    unweighted_accum += tl.sum(pair_couplings, axis=0)
                pair_start += BLOCK_PAIRS

            if HAS_WEIGHTS:
                output_accum = output_accum * scale_val
                output_offset = (
                    batch_index * output_channels + output_channel_offsets[:, None]
                ) * output_dim + output_dim_offsets[None, :]
                tl.store(output + output_offset, output_accum, mask=active[:, None] & active_output_dim[None, :])
            else:
                unweighted_accum = unweighted_accum * scale_val
                tl.store(
                    output + batch_index * output_dim + output_dim_offsets,
                    unweighted_accum,
                    mask=active_output_dim,
                )


@triton.jit(
    do_not_specialize=(
        "batches",
        "upstream_batch_stride",
        "left_batch_stride",
        "right_batch_stride",
        "weights_batch_stride",
        "grad_left_batch_stride",
        "grad_right_batch_stride",
        "grad_weights_batch_stride",
        "scale",
    ),
)
def _coupling_backward(
    upstream,
    left,
    right,
    coefficients,
    weights,
    grad_left,
    grad_right,
    grad_coefficients,
    grad_weights,
    batches,
    left_channels: tl.constexpr,
    right_channels: tl.constexpr,
    output_channels: tl.constexpr,
    upstream_batch_stride,
    upstream_channel_stride,
    upstream_dim_stride,
    left_batch_stride,
    left_channel_stride,
    left_dim_stride,
    right_batch_stride,
    right_channel_stride,
    right_dim_stride,
    coeff_left_stride,
    coeff_right_stride,
    coeff_out_stride,
    weights_batch_stride,
    weights_left_stride,
    weights_right_stride,
    weights_output_stride,
    grad_left_batch_stride,
    grad_right_batch_stride,
    grad_weights_batch_stride,
    left_dim: tl.constexpr,
    right_dim: tl.constexpr,
    output_dim: tl.constexpr,
    scale: tl.float64,
    MODE: tl.constexpr,
    DOUBLE: tl.constexpr,
    NEGATE_UPSTREAM: tl.constexpr,
    NEGATE_LEFT: tl.constexpr,
    NEGATE_RIGHT: tl.constexpr,
    NEGATE_COEFFICIENTS: tl.constexpr,
    NEGATE_WEIGHTS: tl.constexpr,
    HAS_WEIGHTS: tl.constexpr,
    NEED_LEFT: tl.constexpr,
    NEED_RIGHT: tl.constexpr,
    NEED_COEFFICIENTS: tl.constexpr,
    NEED_WEIGHTS: tl.constexpr,
    ATOMIC_GRAD_LEFT: tl.constexpr,
    ATOMIC_GRAD_RIGHT: tl.constexpr,
    ATOMIC_GRAD_WEIGHTS: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    BLOCK_PRIMARY: tl.constexpr,
    BLOCK_OUTPUT_CHANNELS: tl.constexpr,
    BLOCK_LEFT_DIM: tl.constexpr,
    BLOCK_RIGHT_DIM: tl.constexpr,
    BLOCK_RIGHT_CHANNELS: tl.constexpr,
    BLOCK_OUTPUT_DIM: tl.constexpr,
) -> None:
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    scale_val = tl.cast(scale, work)
    left_dim_base = tl.arange(0, BLOCK_LEFT_DIM)
    right_dim_base = tl.arange(0, BLOCK_RIGHT_DIM)
    output_dim_base = tl.arange(0, BLOCK_OUTPUT_DIM)
    program = tl.program_id(0).to(tl.int64)
    num_programs = tl.num_programs(0).to(tl.int64)

    if MODE == MODE_UUU:
        total_rows_64 = tl.cast(batches, tl.int64) * tl.cast(left_channels, tl.int64)
        channels_64 = tl.cast(left_channels, tl.int64)
        row_base = tl.arange(0, BLOCK_PRIMARY).to(tl.int64)
        total_tiles = tl.cdiv(total_rows_64, BLOCK_PRIMARY)

        for tile in range(program, total_tiles, num_programs):
            row_offsets = tile * BLOCK_PRIMARY + row_base
            active = row_offsets < total_rows_64
            batch_index = row_offsets // channels_64
            channel_index = row_offsets % channels_64
            upstream_row = upstream + batch_index * upstream_batch_stride + channel_index * upstream_channel_stride
            left_row = left + batch_index * left_batch_stride + channel_index * left_channel_stride
            right_row = right + batch_index * right_batch_stride + channel_index * right_channel_stride

            if HAS_WEIGHTS:
                weight_value = _load_operand(
                    weights + batch_index * weights_batch_stride + channel_index * weights_left_stride,
                    active,
                    NEGATE_WEIGHTS,
                    work,
                )
            else:
                weight_value = tl.full((BLOCK_PRIMARY,), 1.0, dtype=work)

            if NEED_LEFT or NEED_WEIGHTS:
                grad_weights_accum = tl.zeros((BLOCK_PRIMARY,), dtype=work)
                left_dim_start = 0
                while left_dim_start < left_dim:
                    left_dim_offsets = left_dim_start + left_dim_base
                    active_left_dim = left_dim_offsets < left_dim
                    unweighted_grad_left = tl.zeros((BLOCK_PRIMARY, BLOCK_LEFT_DIM), dtype=work)
                    output_axis = 0
                    while output_axis < output_dim:
                        upstream_value = (
                            _load_operand(
                                upstream_row + output_axis * upstream_dim_stride,
                                active,
                                NEGATE_UPSTREAM,
                                work,
                            )
                            * scale_val
                        )
                        right_axis = 0
                        while right_axis < right_dim:
                            right_value = _load_operand(
                                right_row + right_axis * right_dim_stride,
                                active,
                                NEGATE_RIGHT,
                                work,
                            )
                            coefficient_column = _load_operand(
                                coefficients
                                + left_dim_offsets * coeff_left_stride
                                + right_axis * coeff_right_stride
                                + output_axis * coeff_out_stride,
                                active_left_dim,
                                NEGATE_COEFFICIENTS,
                                work,
                            )
                            unweighted_grad_left += (upstream_value * right_value)[:, None] * coefficient_column[
                                None, :
                            ]
                            right_axis += 1
                        output_axis += 1

                    if NEED_WEIGHTS:
                        if HAS_WEIGHTS:
                            left_matrix = _load_operand(
                                left_row[:, None] + left_dim_offsets[None, :] * left_dim_stride,
                                active[:, None] & active_left_dim[None, :],
                                NEGATE_LEFT,
                                work,
                            )
                            grad_weights_accum += tl.sum(left_matrix * unweighted_grad_left, axis=1)

                    if NEED_LEFT:
                        grad_left_tile = (
                            unweighted_grad_left * weight_value[:, None] if HAS_WEIGHTS else unweighted_grad_left
                        )
                        grad_left_offset = (batch_index * grad_left_batch_stride + channel_index * left_dim)[
                            :, None
                        ] + left_dim_offsets[None, :]
                        active_store = active[:, None] & active_left_dim[None, :]
                        if ATOMIC_GRAD_LEFT:
                            _accumulate_gradient(grad_left + grad_left_offset, grad_left_tile, mask=active_store)
                        else:
                            tl.store(grad_left + grad_left_offset, grad_left_tile, mask=active_store)
                    left_dim_start += BLOCK_LEFT_DIM

                if NEED_WEIGHTS:
                    if HAS_WEIGHTS:
                        if ATOMIC_GRAD_WEIGHTS:
                            _accumulate_gradient(grad_weights + channel_index, grad_weights_accum, mask=active)
                        else:
                            tl.store(
                                grad_weights + batch_index * grad_weights_batch_stride + channel_index,
                                grad_weights_accum,
                                mask=active,
                            )

            if NEED_RIGHT:
                right_dim_start = 0
                while right_dim_start < right_dim:
                    right_dim_offsets = right_dim_start + right_dim_base
                    active_right_dim = right_dim_offsets < right_dim
                    unweighted_grad_right = tl.zeros((BLOCK_PRIMARY, BLOCK_RIGHT_DIM), dtype=work)
                    output_axis = 0
                    while output_axis < output_dim:
                        upstream_value = (
                            _load_operand(
                                upstream_row + output_axis * upstream_dim_stride,
                                active,
                                NEGATE_UPSTREAM,
                                work,
                            )
                            * scale_val
                        )
                        left_axis = 0
                        while left_axis < left_dim:
                            left_value = _load_operand(
                                left_row + left_axis * left_dim_stride,
                                active,
                                NEGATE_LEFT,
                                work,
                            )
                            coefficient_row = _load_operand(
                                coefficients
                                + left_axis * coeff_left_stride
                                + right_dim_offsets * coeff_right_stride
                                + output_axis * coeff_out_stride,
                                active_right_dim,
                                NEGATE_COEFFICIENTS,
                                work,
                            )
                            unweighted_grad_right += (upstream_value * left_value)[:, None] * coefficient_row[None, :]
                            left_axis += 1
                        output_axis += 1
                    grad_right_tile = (
                        unweighted_grad_right * weight_value[:, None] if HAS_WEIGHTS else unweighted_grad_right
                    )
                    grad_right_offset = (batch_index * grad_right_batch_stride + channel_index * right_dim)[
                        :, None
                    ] + right_dim_offsets[None, :]
                    active_store = active[:, None] & active_right_dim[None, :]
                    if ATOMIC_GRAD_RIGHT:
                        _accumulate_gradient(grad_right + grad_right_offset, grad_right_tile, mask=active_store)
                    else:
                        tl.store(grad_right + grad_right_offset, grad_right_tile, mask=active_store)
                    right_dim_start += BLOCK_RIGHT_DIM

            if NEED_COEFFICIENTS:
                output_dim_start = 0
                while output_dim_start < output_dim:
                    output_dim_offsets = output_dim_start + output_dim_base
                    active_output_dim = output_dim_offsets < output_dim
                    upstream_tile = (
                        _load_operand(
                            upstream_row[:, None] + output_dim_offsets[None, :] * upstream_dim_stride,
                            active[:, None] & active_output_dim[None, :],
                            NEGATE_UPSTREAM,
                            work,
                        )
                        * scale_val
                    )
                    if HAS_WEIGHTS:
                        upstream_tile = upstream_tile * weight_value[:, None]
                    left_axis = 0
                    while left_axis < left_dim:
                        left_value = _load_operand(left_row + left_axis * left_dim_stride, active, NEGATE_LEFT, work)
                        left_upstream = left_value[:, None] * upstream_tile
                        right_axis = 0
                        while right_axis < right_dim:
                            right_value = _load_operand(
                                right_row + right_axis * right_dim_stride,
                                active,
                                NEGATE_RIGHT,
                                work,
                            )
                            gc_vec = tl.sum(right_value[:, None] * left_upstream, axis=0)
                            _accumulate_gradient(
                                grad_coefficients
                                + (left_axis * right_dim + right_axis) * output_dim
                                + output_dim_offsets,
                                gc_vec,
                                mask=active_output_dim,
                            )
                            right_axis += 1
                        left_axis += 1
                    output_dim_start += BLOCK_OUTPUT_DIM

    if MODE == MODE_UVU:
        channel_tiles = tl.cdiv(left_channels, BLOCK_PRIMARY)
        total_tiles = tl.cast(batches, tl.int64) * channel_tiles
        channel_base = tl.arange(0, BLOCK_PRIMARY)

        for tile in range(program, total_tiles, num_programs):
            batch_index = tile // channel_tiles
            channel_tile = tile % channel_tiles
            channel_offsets = channel_tile * BLOCK_PRIMARY + channel_base
            active = channel_offsets < left_channels
            upstream_row = upstream + batch_index * upstream_batch_stride + channel_offsets * upstream_channel_stride
            left_row = left + batch_index * left_batch_stride + channel_offsets * left_channel_stride
            right_batch = right + batch_index * right_batch_stride
            weights_row = (
                weights + batch_index * weights_batch_stride + channel_offsets * weights_left_stride
                if HAS_WEIGHTS
                else weights
            )

            if NEED_RIGHT or NEED_WEIGHTS:
                right_dim_start = 0
                while right_dim_start < right_dim:
                    right_dim_offsets = right_dim_start + right_dim_base
                    active_right_dim = right_dim_offsets < right_dim
                    projected_upstream = tl.zeros((BLOCK_PRIMARY, BLOCK_RIGHT_DIM), dtype=work)
                    output_axis = 0
                    while output_axis < output_dim:
                        upstream_value = (
                            _load_operand(
                                upstream_row + output_axis * upstream_dim_stride,
                                active,
                                NEGATE_UPSTREAM,
                                work,
                            )
                            * scale_val
                        )
                        left_axis = 0
                        while left_axis < left_dim:
                            left_value = _load_operand(
                                left_row + left_axis * left_dim_stride,
                                active,
                                NEGATE_LEFT,
                                work,
                            )
                            coefficient_row = _load_operand(
                                coefficients
                                + left_axis * coeff_left_stride
                                + right_dim_offsets * coeff_right_stride
                                + output_axis * coeff_out_stride,
                                active_right_dim,
                                NEGATE_COEFFICIENTS,
                                work,
                            )
                            projected_upstream += (upstream_value * left_value)[:, None] * coefficient_row[None, :]
                            left_axis += 1
                        output_axis += 1

                    right_channel = 0
                    while right_channel < right_channels:
                        if NEED_WEIGHTS:
                            if HAS_WEIGHTS:
                                right_vector = _load_operand(
                                    right_batch
                                    + right_channel * right_channel_stride
                                    + right_dim_offsets * right_dim_stride,
                                    active_right_dim,
                                    NEGATE_RIGHT,
                                    work,
                                )
                                grad_weights_value = tl.sum(projected_upstream * right_vector[None, :], axis=1)
                                if ATOMIC_GRAD_WEIGHTS:
                                    grad_weights_offset = channel_offsets * right_channels + right_channel
                                    _accumulate_gradient(
                                        grad_weights + grad_weights_offset, grad_weights_value, mask=active
                                    )
                                else:
                                    grad_weights_offset = (
                                        batch_index * grad_weights_batch_stride
                                        + channel_offsets * right_channels
                                        + right_channel
                                    )
                                    prev_gw = tl.load(
                                        grad_weights + grad_weights_offset,
                                        mask=active & (right_dim_start > 0),
                                        other=0.0,
                                    ).to(work)
                                    tl.store(
                                        grad_weights + grad_weights_offset,
                                        prev_gw + grad_weights_value,
                                        mask=active,
                                    )
                        if NEED_RIGHT:
                            if HAS_WEIGHTS:
                                weight_value = _load_operand(
                                    weights_row + right_channel * weights_right_stride,
                                    active,
                                    NEGATE_WEIGHTS,
                                    work,
                                )
                                grad_right_channel = tl.sum(projected_upstream * weight_value[:, None], axis=0)
                            else:
                                grad_right_channel = tl.sum(projected_upstream, axis=0)
                            grad_right_offset = (
                                batch_index * grad_right_batch_stride + right_channel * right_dim + right_dim_offsets
                            )
                            if ATOMIC_GRAD_RIGHT:
                                _accumulate_gradient(
                                    grad_right + grad_right_offset, grad_right_channel, mask=active_right_dim
                                )
                            else:
                                tl.store(grad_right + grad_right_offset, grad_right_channel, mask=active_right_dim)
                        right_channel += 1
                    right_dim_start += BLOCK_RIGHT_DIM

            if NEED_LEFT:
                left_dim_start = 0
                while left_dim_start < left_dim:
                    left_dim_offsets = left_dim_start + left_dim_base
                    active_left_dim = left_dim_offsets < left_dim
                    grad_left_accum = tl.zeros((BLOCK_PRIMARY, BLOCK_LEFT_DIM), dtype=work)
                    right_axis = 0
                    while right_axis < right_dim:
                        projected_right = tl.zeros((BLOCK_PRIMARY,), dtype=work)
                        right_channel = 0
                        while right_channel < right_channels:
                            right_value = _load_scalar(
                                right_batch + right_channel * right_channel_stride + right_axis * right_dim_stride,
                                NEGATE_RIGHT,
                                work,
                            )
                            if HAS_WEIGHTS:
                                weight_value = _load_operand(
                                    weights_row + right_channel * weights_right_stride,
                                    active,
                                    NEGATE_WEIGHTS,
                                    work,
                                )
                                projected_right += weight_value * right_value
                            else:
                                projected_right += right_value
                            right_channel += 1
                        output_axis = 0
                        while output_axis < output_dim:
                            upstream_value = (
                                _load_operand(
                                    upstream_row + output_axis * upstream_dim_stride,
                                    active,
                                    NEGATE_UPSTREAM,
                                    work,
                                )
                                * scale_val
                            )
                            coefficient_column = _load_operand(
                                coefficients
                                + left_dim_offsets * coeff_left_stride
                                + right_axis * coeff_right_stride
                                + output_axis * coeff_out_stride,
                                active_left_dim,
                                NEGATE_COEFFICIENTS,
                                work,
                            )
                            grad_left_accum += (projected_right * upstream_value)[:, None] * coefficient_column[None, :]
                            output_axis += 1
                        right_axis += 1

                    grad_left_offset = (batch_index * grad_left_batch_stride + channel_offsets * left_dim)[
                        :, None
                    ] + left_dim_offsets[None, :]
                    active_store = active[:, None] & active_left_dim[None, :]
                    if ATOMIC_GRAD_LEFT:
                        _accumulate_gradient(grad_left + grad_left_offset, grad_left_accum, mask=active_store)
                    else:
                        tl.store(grad_left + grad_left_offset, grad_left_accum, mask=active_store)
                    left_dim_start += BLOCK_LEFT_DIM

            if NEED_COEFFICIENTS:
                right_axis = 0
                while right_axis < right_dim:
                    projected_right = tl.zeros((BLOCK_PRIMARY,), dtype=work)
                    right_channel = 0
                    while right_channel < right_channels:
                        right_value = _load_scalar(
                            right_batch + right_channel * right_channel_stride + right_axis * right_dim_stride,
                            NEGATE_RIGHT,
                            work,
                        )
                        if HAS_WEIGHTS:
                            weight_value = _load_operand(
                                weights_row + right_channel * weights_right_stride,
                                active,
                                NEGATE_WEIGHTS,
                                work,
                            )
                            projected_right += weight_value * right_value
                        else:
                            projected_right += right_value
                        right_channel += 1
                    output_dim_start = 0
                    while output_dim_start < output_dim:
                        output_dim_offsets = output_dim_start + output_dim_base
                        active_output_dim = output_dim_offsets < output_dim
                        upstream_tile = (
                            _load_operand(
                                upstream_row[:, None] + output_dim_offsets[None, :] * upstream_dim_stride,
                                active[:, None] & active_output_dim[None, :],
                                NEGATE_UPSTREAM,
                                work,
                            )
                            * scale_val
                        )
                        right_upstream = projected_right[:, None] * upstream_tile
                        left_axis = 0
                        while left_axis < left_dim:
                            left_value = _load_operand(
                                left_row + left_axis * left_dim_stride,
                                active,
                                NEGATE_LEFT,
                                work,
                            )
                            gc_vec = tl.sum(left_value[:, None] * right_upstream, axis=0)
                            _accumulate_gradient(
                                grad_coefficients
                                + (left_axis * right_dim + right_axis) * output_dim
                                + output_dim_offsets,
                                gc_vec,
                                mask=active_output_dim,
                            )
                            left_axis += 1
                        output_dim_start += BLOCK_OUTPUT_DIM
                    right_axis += 1

    if MODE == MODE_UVUV:
        channel_tiles = tl.cdiv(left_channels, BLOCK_PRIMARY)
        total_tiles = tl.cast(batches, tl.int64) * channel_tiles
        channel_base = tl.arange(0, BLOCK_PRIMARY)

        for tile in range(program, total_tiles, num_programs):
            batch_index = tile // channel_tiles
            channel_tile = tile % channel_tiles
            channel_offsets = channel_tile * BLOCK_PRIMARY + channel_base
            active = channel_offsets < left_channels
            left_row = left + batch_index * left_batch_stride + channel_offsets * left_channel_stride
            right_batch = right + batch_index * right_batch_stride
            weights_row = (
                weights + batch_index * weights_batch_stride + channel_offsets * weights_left_stride
                if HAS_WEIGHTS
                else weights
            )

            if NEED_RIGHT or NEED_WEIGHTS or NEED_COEFFICIENTS:
                right_channel = 0
                while right_channel < right_channels:
                    upstream_row = (
                        upstream
                        + batch_index * upstream_batch_stride
                        + (channel_offsets * right_channels + right_channel) * upstream_channel_stride
                    )
                    if HAS_WEIGHTS:
                        weight_value = _load_operand(
                            weights_row + right_channel * weights_right_stride,
                            active,
                            NEGATE_WEIGHTS,
                            work,
                        )
                    else:
                        weight_value = tl.full((BLOCK_PRIMARY,), 1.0, dtype=work)

                    if NEED_RIGHT or NEED_WEIGHTS:
                        right_dim_start = 0
                        while right_dim_start < right_dim:
                            right_dim_offsets = right_dim_start + right_dim_base
                            active_right_dim = right_dim_offsets < right_dim
                            projected_upstream = tl.zeros((BLOCK_PRIMARY, BLOCK_RIGHT_DIM), dtype=work)
                            output_axis = 0
                            while output_axis < output_dim:
                                upstream_value = (
                                    _load_operand(
                                        upstream_row + output_axis * upstream_dim_stride,
                                        active,
                                        NEGATE_UPSTREAM,
                                        work,
                                    )
                                    * scale_val
                                )
                                left_axis = 0
                                while left_axis < left_dim:
                                    left_value = _load_operand(
                                        left_row + left_axis * left_dim_stride,
                                        active,
                                        NEGATE_LEFT,
                                        work,
                                    )
                                    coefficient_row = _load_operand(
                                        coefficients
                                        + left_axis * coeff_left_stride
                                        + right_dim_offsets * coeff_right_stride
                                        + output_axis * coeff_out_stride,
                                        active_right_dim,
                                        NEGATE_COEFFICIENTS,
                                        work,
                                    )
                                    projected_upstream += (upstream_value * left_value)[:, None] * coefficient_row[
                                        None, :
                                    ]
                                    left_axis += 1
                                output_axis += 1

                            if NEED_WEIGHTS:
                                if HAS_WEIGHTS:
                                    right_vector = _load_operand(
                                        right_batch
                                        + right_channel * right_channel_stride
                                        + right_dim_offsets * right_dim_stride,
                                        active_right_dim,
                                        NEGATE_RIGHT,
                                        work,
                                    )
                                    grad_weights_value = tl.sum(projected_upstream * right_vector[None, :], axis=1)
                                    if ATOMIC_GRAD_WEIGHTS:
                                        grad_weights_offset = channel_offsets * right_channels + right_channel
                                        _accumulate_gradient(
                                            grad_weights + grad_weights_offset, grad_weights_value, mask=active
                                        )
                                    else:
                                        grad_weights_offset = (
                                            batch_index * grad_weights_batch_stride
                                            + channel_offsets * right_channels
                                            + right_channel
                                        )
                                        prev_gw = tl.load(
                                            grad_weights + grad_weights_offset,
                                            mask=active & (right_dim_start > 0),
                                            other=0.0,
                                        ).to(work)
                                        tl.store(
                                            grad_weights + grad_weights_offset,
                                            prev_gw + grad_weights_value,
                                            mask=active,
                                        )
                            if NEED_RIGHT:
                                grad_right_channel = tl.sum(
                                    projected_upstream * weight_value[:, None] if HAS_WEIGHTS else projected_upstream,
                                    axis=0,
                                )
                                grad_right_offset = (
                                    batch_index * grad_right_batch_stride
                                    + right_channel * right_dim
                                    + right_dim_offsets
                                )
                                if ATOMIC_GRAD_RIGHT:
                                    _accumulate_gradient(
                                        grad_right + grad_right_offset, grad_right_channel, mask=active_right_dim
                                    )
                                else:
                                    tl.store(grad_right + grad_right_offset, grad_right_channel, mask=active_right_dim)
                            right_dim_start += BLOCK_RIGHT_DIM

                    if NEED_COEFFICIENTS:
                        output_dim_start = 0
                        while output_dim_start < output_dim:
                            output_dim_offsets = output_dim_start + output_dim_base
                            active_output_dim = output_dim_offsets < output_dim
                            upstream_tile = (
                                _load_operand(
                                    upstream_row[:, None] + output_dim_offsets[None, :] * upstream_dim_stride,
                                    active[:, None] & active_output_dim[None, :],
                                    NEGATE_UPSTREAM,
                                    work,
                                )
                                * scale_val
                            )
                            if HAS_WEIGHTS:
                                upstream_tile = upstream_tile * weight_value[:, None]
                            left_axis = 0
                            while left_axis < left_dim:
                                left_value = _load_operand(
                                    left_row + left_axis * left_dim_stride,
                                    active,
                                    NEGATE_LEFT,
                                    work,
                                )
                                q_vec = tl.sum(left_value[:, None] * upstream_tile, axis=0)
                                right_axis = 0
                                while right_axis < right_dim:
                                    right_scalar = _load_scalar(
                                        right_batch
                                        + right_channel * right_channel_stride
                                        + right_axis * right_dim_stride,
                                        NEGATE_RIGHT,
                                        work,
                                    )
                                    _accumulate_gradient(
                                        grad_coefficients
                                        + (left_axis * right_dim + right_axis) * output_dim
                                        + output_dim_offsets,
                                        right_scalar * q_vec,
                                        mask=active_output_dim,
                                    )
                                    right_axis += 1
                                left_axis += 1
                            output_dim_start += BLOCK_OUTPUT_DIM
                    right_channel += 1

            if NEED_LEFT:
                left_dim_start = 0
                while left_dim_start < left_dim:
                    left_dim_offsets = left_dim_start + left_dim_base
                    active_left_dim = left_dim_offsets < left_dim
                    grad_left_accum = tl.zeros((BLOCK_PRIMARY, BLOCK_LEFT_DIM), dtype=work)
                    right_channel = 0
                    while right_channel < right_channels:
                        upstream_row = (
                            upstream
                            + batch_index * upstream_batch_stride
                            + (channel_offsets * right_channels + right_channel) * upstream_channel_stride
                        )
                        if HAS_WEIGHTS:
                            weight_value = _load_operand(
                                weights_row + right_channel * weights_right_stride,
                                active,
                                NEGATE_WEIGHTS,
                                work,
                            )
                        else:
                            weight_value = tl.full((BLOCK_PRIMARY,), 1.0, dtype=work)
                        right_axis = 0
                        while right_axis < right_dim:
                            right_value = _load_scalar(
                                right_batch + right_channel * right_channel_stride + right_axis * right_dim_stride,
                                NEGATE_RIGHT,
                                work,
                            )
                            weighted_right = (
                                weight_value * right_value
                                if HAS_WEIGHTS
                                else tl.full((BLOCK_PRIMARY,), right_value, dtype=work)
                            )
                            output_axis = 0
                            while output_axis < output_dim:
                                upstream_value = (
                                    _load_operand(
                                        upstream_row + output_axis * upstream_dim_stride,
                                        active,
                                        NEGATE_UPSTREAM,
                                        work,
                                    )
                                    * scale_val
                                )
                                coefficient_column = _load_operand(
                                    coefficients
                                    + left_dim_offsets * coeff_left_stride
                                    + right_axis * coeff_right_stride
                                    + output_axis * coeff_out_stride,
                                    active_left_dim,
                                    NEGATE_COEFFICIENTS,
                                    work,
                                )
                                grad_left_accum += (weighted_right * upstream_value)[:, None] * coefficient_column[
                                    None, :
                                ]
                                output_axis += 1
                            right_axis += 1
                        right_channel += 1

                    grad_left_offset = (batch_index * grad_left_batch_stride + channel_offsets * left_dim)[
                        :, None
                    ] + left_dim_offsets[None, :]
                    active_store = active[:, None] & active_left_dim[None, :]
                    if ATOMIC_GRAD_LEFT:
                        _accumulate_gradient(grad_left + grad_left_offset, grad_left_accum, mask=active_store)
                    else:
                        tl.store(grad_left + grad_left_offset, grad_left_accum, mask=active_store)
                    left_dim_start += BLOCK_LEFT_DIM

    if MODE == MODE_UVW or MODE == MODE_UUW:
        PAIRWISE: tl.constexpr = MODE == MODE_UVW
        block_u: tl.constexpr = BLOCK_PRIMARY // BLOCK_RIGHT_CHANNELS
        left_tiles = tl.cdiv(left_channels, block_u)
        pair_tiles = left_tiles * tl.cdiv(right_channels, BLOCK_RIGHT_CHANNELS) if PAIRWISE else left_tiles
        total_tiles = tl.cast(batches, tl.int64) * pair_tiles
        pair_base = tl.arange(0, BLOCK_PRIMARY)
        output_channel_base = tl.arange(0, BLOCK_OUTPUT_CHANNELS)

        for tile in range(program, total_tiles, num_programs):
            pair_tile = tile % pair_tiles
            batch_index = tile // pair_tiles
            left_channel = (pair_tile % left_tiles) * block_u + pair_base // BLOCK_RIGHT_CHANNELS
            active = left_channel < left_channels
            left_batch = left + batch_index * left_batch_stride
            right_batch = right + batch_index * right_batch_stride
            weights_batch = weights + batch_index * weights_batch_stride if HAS_WEIGHTS else weights

            if PAIRWISE:
                right_start = pair_tile // left_tiles * BLOCK_RIGHT_CHANNELS
                right_channel = right_start + pair_base % BLOCK_RIGHT_CHANNELS
                active = active & (right_channel < right_channels)
                pair_offsets = left_channel * right_channels + right_channel
                weights_row_offsets = left_channel * weights_left_stride + right_channel * weights_right_stride
            else:
                pair_offsets = left_channel
                right_channel = left_channel
                weights_row_offsets = left_channel * weights_left_stride

            output_dim_start = 0
            while output_dim_start < output_dim:
                output_dim_offsets = output_dim_start + output_dim_base
                active_output_dim = output_dim_offsets < output_dim
                chunk_limit = tl.minimum(output_dim - output_dim_start, BLOCK_OUTPUT_DIM)

                pair_couplings = tl.zeros((BLOCK_PRIMARY, BLOCK_OUTPUT_DIM), dtype=work)
                if NEED_WEIGHTS:
                    if HAS_WEIGHTS:
                        left_axis = 0
                        while left_axis < left_dim:
                            left_value = _load_operand(
                                left_batch + left_channel * left_channel_stride + left_axis * left_dim_stride,
                                active,
                                NEGATE_LEFT,
                                work,
                            )
                            projected = tl.zeros((BLOCK_PRIMARY, BLOCK_OUTPUT_DIM), dtype=work)
                            right_axis = 0
                            while right_axis < right_dim:
                                right_value = _load_operand(
                                    right_batch + right_channel * right_channel_stride + right_axis * right_dim_stride,
                                    active,
                                    NEGATE_RIGHT,
                                    work,
                                )
                                coefficient_value = _load_operand(
                                    coefficients
                                    + left_axis * coeff_left_stride
                                    + right_axis * coeff_right_stride
                                    + output_dim_offsets * coeff_out_stride,
                                    active_output_dim,
                                    NEGATE_COEFFICIENTS,
                                    work,
                                )
                                projected += right_value[:, None] * coefficient_value[None, :]
                                right_axis += 1
                            pair_couplings += left_value[:, None] * projected
                            left_axis += 1
                        pair_couplings = pair_couplings * scale_val

                grad_pair_couplings = tl.zeros((BLOCK_PRIMARY, BLOCK_OUTPUT_DIM), dtype=work)
                if HAS_WEIGHTS:
                    output_channel_start = 0
                    while output_channel_start < output_channels:
                        output_channel_offsets = output_channel_start + output_channel_base
                        active_output_channels = output_channel_offsets < output_channels
                        upstream_tile = _load_operand(
                            upstream
                            + batch_index * upstream_batch_stride
                            + output_channel_offsets[:, None] * upstream_channel_stride
                            + output_dim_offsets[None, :] * upstream_dim_stride,
                            active_output_channels[:, None] & active_output_dim[None, :],
                            NEGATE_UPSTREAM,
                            work,
                        )
                        if NEED_WEIGHTS:
                            if DOUBLE:
                                grad_weights_tile = tl.sum(
                                    pair_couplings[:, None, :] * upstream_tile[None, :, :],
                                    axis=2,
                                )
                            else:
                                grad_weights_tile = tl.dot(
                                    pair_couplings,
                                    tl.trans(upstream_tile),
                                    input_precision=INPUT_PRECISION,
                                    out_dtype=tl.float32,
                                )
                            active_store = active[:, None] & active_output_channels[None, :]
                            if ATOMIC_GRAD_WEIGHTS:
                                grad_weights_offset = (
                                    pair_offsets[:, None] * output_channels + output_channel_offsets[None, :]
                                )
                                _accumulate_gradient(
                                    grad_weights + grad_weights_offset, grad_weights_tile, mask=active_store
                                )
                            else:
                                grad_weights_offset = (
                                    batch_index * grad_weights_batch_stride
                                    + pair_offsets[:, None] * output_channels
                                    + output_channel_offsets[None, :]
                                )
                                prev_gw = tl.load(
                                    grad_weights + grad_weights_offset,
                                    mask=active_store & (output_dim_start > 0),
                                    other=0.0,
                                ).to(work)
                                tl.store(
                                    grad_weights + grad_weights_offset,
                                    prev_gw + grad_weights_tile,
                                    mask=active_store,
                                )
                        if NEED_LEFT or NEED_RIGHT or NEED_COEFFICIENTS:
                            weight_tile = _load_operand(
                                weights_batch
                                + weights_row_offsets[:, None]
                                + output_channel_offsets[None, :] * weights_output_stride,
                                active[:, None] & active_output_channels[None, :],
                                NEGATE_WEIGHTS,
                                work,
                            )
                            if DOUBLE:
                                grad_pair_couplings += tl.sum(
                                    weight_tile[:, :, None] * upstream_tile[None, :, :],
                                    axis=1,
                                )
                            else:
                                grad_pair_couplings = tl.dot(
                                    weight_tile,
                                    upstream_tile,
                                    grad_pair_couplings,
                                    input_precision=INPUT_PRECISION,
                                    out_dtype=tl.float32,
                                )
                        output_channel_start += BLOCK_OUTPUT_CHANNELS
                else:
                    if NEED_LEFT or NEED_RIGHT or NEED_COEFFICIENTS:
                        upstream_vector = _load_operand(
                            upstream + batch_index * upstream_batch_stride + output_dim_offsets * upstream_dim_stride,
                            active_output_dim,
                            NEGATE_UPSTREAM,
                            work,
                        )
                        grad_pair_couplings = tl.where(active[:, None], upstream_vector[None, :], 0.0)

                if NEED_LEFT or NEED_RIGHT or NEED_COEFFICIENTS:
                    grad_pair_couplings = grad_pair_couplings * scale_val

                if PAIRWISE and (NEED_RIGHT or NEED_COEFFICIENTS):
                    # Sum the left channels once for each right operand.
                    # Both the coefficient and right VJPs reuse this sum.
                    active_pairs = active[:, None] & active_output_dim[None, :]
                    right_indices = right_start + tl.arange(0, BLOCK_RIGHT_CHANNELS)
                    right_dim_start = 0
                    while right_dim_start < right_dim:
                        right_dim_offsets = right_dim_start + right_dim_base
                        active_right_dim = right_dim_offsets < right_dim
                        active_right = (right_indices[:, None] < right_channels) & active_right_dim[None, :]
                        if NEED_COEFFICIENTS:
                            right_value = _load_operand(
                                right_batch
                                + right_indices[:, None] * right_channel_stride
                                + right_dim_offsets[None, :] * right_dim_stride,
                                active_right,
                                NEGATE_RIGHT,
                                work,
                            )
                        grad_right_vec = tl.zeros((BLOCK_RIGHT_CHANNELS, BLOCK_RIGHT_DIM), dtype=work)
                        left_axis = 0
                        while left_axis < left_dim:
                            left_value = _load_operand(
                                left_batch + left_channel * left_channel_stride + left_axis * left_dim_stride,
                                active,
                                NEGATE_LEFT,
                                work,
                            )
                            weighted = tl.where(active_pairs, left_value[:, None] * grad_pair_couplings, 0.0)
                            joint = tl.sum(tl.reshape(weighted, (block_u, BLOCK_RIGHT_CHANNELS, BLOCK_OUTPUT_DIM)), 0)
                            valid = active_right_dim[:, None] & active_output_dim[None, :]
                            if NEED_RIGHT:
                                coeff = _load_operand(
                                    coefficients
                                    + left_axis * coeff_left_stride
                                    + right_dim_offsets[:, None] * coeff_right_stride
                                    + output_dim_offsets[None, :] * coeff_out_stride,
                                    valid,
                                    NEGATE_COEFFICIENTS,
                                    work,
                                )
                                grad_right_vec += tl.sum(coeff[None, :, :] * joint[:, None, :], 2)
                            if NEED_COEFFICIENTS:
                                address = (left_axis * right_dim + right_dim_offsets[:, None]) * output_dim
                                _accumulate_gradient(
                                    grad_coefficients + address + output_dim_offsets[None, :],
                                    tl.sum(right_value[:, :, None] * joint[:, None, :], 0),
                                    mask=valid,
                                )
                            left_axis += 1
                        if NEED_RIGHT:
                            row = batch_index * grad_right_batch_stride + right_indices * right_dim
                            ptr = grad_right + row[:, None] + right_dim_offsets[None, :]
                            if ATOMIC_GRAD_RIGHT:
                                _accumulate_gradient(ptr, grad_right_vec, mask=active_right)
                            else:
                                if output_dim > BLOCK_OUTPUT_DIM:
                                    grad_right_vec += tl.load(
                                        ptr, mask=active_right & (output_dim_start > 0), other=0.0
                                    ).to(work)
                                tl.store(ptr, grad_right_vec, mask=active_right)
                        right_dim_start += BLOCK_RIGHT_DIM

                if NEED_COEFFICIENTS and not PAIRWISE:
                    left_axis = 0
                    while left_axis < left_dim:
                        left_value = _load_operand(
                            left_batch + left_channel * left_channel_stride + left_axis * left_dim_stride,
                            active,
                            NEGATE_LEFT,
                            work,
                        )
                        left_pair = left_value[:, None] * grad_pair_couplings
                        right_axis = 0
                        while right_axis < right_dim:
                            right_value = _load_operand(
                                right_batch + right_channel * right_channel_stride + right_axis * right_dim_stride,
                                active,
                                NEGATE_RIGHT,
                                work,
                            )
                            gc_vec = tl.sum(right_value[:, None] * left_pair, axis=0)
                            _accumulate_gradient(
                                grad_coefficients
                                + (left_axis * right_dim + right_axis) * output_dim
                                + output_dim_offsets,
                                gc_vec,
                                mask=active_output_dim,
                            )
                            right_axis += 1
                        left_axis += 1

                if NEED_LEFT:
                    left_dim_start = 0
                    while left_dim_start < left_dim:
                        left_dim_offsets = left_dim_start + left_dim_base
                        active_left_dim = left_dim_offsets < left_dim
                        grad_left_accum = tl.zeros((BLOCK_PRIMARY, BLOCK_LEFT_DIM), dtype=work)
                        local_out = 0
                        while local_out < chunk_limit:
                            output_axis = output_dim_start + local_out
                            grad_pair_slice = _pair_component(grad_pair_couplings, local_out)
                            right_axis = 0
                            while right_axis < right_dim:
                                right_value = _load_operand(
                                    right_batch + right_channel * right_channel_stride + right_axis * right_dim_stride,
                                    active,
                                    NEGATE_RIGHT,
                                    work,
                                )
                                coefficient_column = _load_operand(
                                    coefficients
                                    + left_dim_offsets * coeff_left_stride
                                    + right_axis * coeff_right_stride
                                    + output_axis * coeff_out_stride,
                                    active_left_dim,
                                    NEGATE_COEFFICIENTS,
                                    work,
                                )
                                grad_left_accum += (grad_pair_slice * right_value)[:, None] * coefficient_column[
                                    None, :
                                ]
                                right_axis += 1
                            local_out += 1

                        grad_left_offset = (batch_index * grad_left_batch_stride + left_channel * left_dim)[
                            :, None
                        ] + left_dim_offsets[None, :]
                        active_store = active[:, None] & active_left_dim[None, :]
                        if ATOMIC_GRAD_LEFT:
                            _accumulate_gradient(grad_left + grad_left_offset, grad_left_accum, mask=active_store)
                        else:
                            prev_gl = tl.load(
                                grad_left + grad_left_offset,
                                mask=active_store & (output_dim_start > 0),
                                other=0.0,
                            ).to(work)
                            tl.store(grad_left + grad_left_offset, prev_gl + grad_left_accum, mask=active_store)
                        left_dim_start += BLOCK_LEFT_DIM

                if NEED_RIGHT and not PAIRWISE:
                    right_dim_start = 0
                    while right_dim_start < right_dim:
                        right_dim_offsets = right_dim_start + right_dim_base
                        active_right_dim = right_dim_offsets < right_dim
                        grad_right_accum = tl.zeros((BLOCK_PRIMARY, BLOCK_RIGHT_DIM), dtype=work)
                        local_out = 0
                        while local_out < chunk_limit:
                            output_axis = output_dim_start + local_out
                            grad_pair_slice = _pair_component(grad_pair_couplings, local_out)
                            left_axis = 0
                            while left_axis < left_dim:
                                left_value = _load_operand(
                                    left_batch + left_channel * left_channel_stride + left_axis * left_dim_stride,
                                    active,
                                    NEGATE_LEFT,
                                    work,
                                )
                                coefficient_row = _load_operand(
                                    coefficients
                                    + left_axis * coeff_left_stride
                                    + right_dim_offsets * coeff_right_stride
                                    + output_axis * coeff_out_stride,
                                    active_right_dim,
                                    NEGATE_COEFFICIENTS,
                                    work,
                                )
                                grad_right_accum += (grad_pair_slice * left_value)[:, None] * coefficient_row[None, :]
                                left_axis += 1
                            local_out += 1

                        grad_right_offset = (batch_index * grad_right_batch_stride + right_channel * right_dim)[
                            :, None
                        ] + right_dim_offsets[None, :]
                        active_store = active[:, None] & active_right_dim[None, :]
                        if ATOMIC_GRAD_RIGHT:
                            _accumulate_gradient(grad_right + grad_right_offset, grad_right_accum, mask=active_store)
                        else:
                            prev_gr = tl.load(
                                grad_right + grad_right_offset,
                                mask=active_store & (output_dim_start > 0),
                                other=0.0,
                            ).to(work)
                            tl.store(grad_right + grad_right_offset, prev_gr + grad_right_accum, mask=active_store)
                        right_dim_start += BLOCK_RIGHT_DIM

                output_dim_start += BLOCK_OUTPUT_DIM
