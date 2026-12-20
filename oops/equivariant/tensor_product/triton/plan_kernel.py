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

from .coupling_kernel import _load_operand, _load_scalar

MODE_UUU = tl.constexpr(0)
MODE_UVU = tl.constexpr(1)
MODE_UVV = tl.constexpr(2)
MODE_UVUV = tl.constexpr(3)
MODE_UUW = tl.constexpr(4)
MODE_UVW = tl.constexpr(5)


@triton.jit(
    do_not_specialize=(
        "batches",
        "left_batch_stride",
        "right_batch_stride",
        "weights_batch_stride",
        "output_batch_stride",
    ),
)
def _plan_forward(
    left,
    right,
    weights,
    forward_tiles,
    forward_paths,
    packed_coefficients,
    output,
    batches,
    num_tiles,
    left_batch_stride,
    left_col_stride,
    right_batch_stride,
    right_col_stride,
    weights_batch_stride,
    weights_col_stride,
    output_batch_stride,
    DOUBLE: tl.constexpr,
    NEGATE_LEFT: tl.constexpr,
    NEGATE_RIGHT: tl.constexpr,
    NEGATE_WEIGHTS: tl.constexpr,
    SINGLE_MODE: tl.constexpr,
    HAS_DENSE_MODE: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    BLOCK_CHANNELS: tl.constexpr,
    BLOCK_PAIRS: tl.constexpr,
    BLOCK_OUTPUT_DIM: tl.constexpr,
) -> None:
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    batch_waves = tl.cdiv(tl.cast(batches, tl.int64), 32)
    total_tasks = batch_waves * num_tiles * 32
    channel_base = tl.arange(0, BLOCK_CHANNELS)
    pair_base = tl.arange(0, BLOCK_PAIRS)
    output_dim_base = tl.arange(0, BLOCK_OUTPUT_DIM)

    program = tl.program_id(0).to(tl.int64)
    num_programs = tl.num_programs(0).to(tl.int64)

    for task in range(program, total_tasks, num_programs):
        remainder = task % (num_tiles * 32)
        wave = task // (num_tiles * 32)
        tile_index = (remainder // 32).to(tl.int32)
        raw_batch = wave * 32 + (remainder % 32)
        active_batch = raw_batch < batches
        batch_index = tl.minimum(raw_batch, batches - 1)

        tile_descriptor = forward_tiles + tile_index * 7
        output_start = tl.load(tile_descriptor + 0)
        channel_start = tl.load(tile_descriptor + 1)
        output_channels = tl.load(tile_descriptor + 2)
        dim_start = tl.load(tile_descriptor + 3)
        output_dim = tl.load(tile_descriptor + 4)
        path_begin = tl.load(tile_descriptor + 5)
        path_end = tl.where(active_batch, tl.load(tile_descriptor + 6), path_begin)

        channel_offsets = channel_start + channel_base
        output_dim_offsets = dim_start + output_dim_base
        active = (channel_offsets < output_channels) & active_batch
        active_output_dim = output_dim_offsets < output_dim
        output_accum = tl.zeros((BLOCK_CHANNELS, BLOCK_OUTPUT_DIM), dtype=work)

        left_row = left + batch_index * left_batch_stride
        right_row = right + batch_index * right_batch_stride
        weights_row = weights + batch_index * weights_batch_stride

        path_index = path_begin
        while path_index < path_end:
            path_descriptor = forward_paths + path_index * 9
            left_start = tl.load(path_descriptor + 0)
            left_channels = tl.load(path_descriptor + 1)
            left_dim = tl.load(path_descriptor + 2)
            right_start = tl.load(path_descriptor + 3)
            right_channels = tl.load(path_descriptor + 4)
            right_dim = tl.load(path_descriptor + 5)
            coefficients_offset = tl.load(path_descriptor + 6)
            weight_offset = tl.load(path_descriptor + 7)
            if SINGLE_MODE >= 0:
                mode = SINGLE_MODE
            else:
                mode = tl.load(path_descriptor + 8)
            path_coefficients = packed_coefficients + coefficients_offset

            if mode == MODE_UUU:
                path_accum = tl.zeros((BLOCK_CHANNELS, BLOCK_OUTPUT_DIM), dtype=work)
                left_axis = 0
                while left_axis < left_dim:
                    left_value = _load_operand(
                        left_row + (left_start + channel_offsets * left_dim + left_axis) * left_col_stride,
                        active,
                        NEGATE_LEFT,
                        work,
                    )
                    projected = tl.zeros((BLOCK_CHANNELS, BLOCK_OUTPUT_DIM), dtype=work)
                    right_axis = 0
                    while right_axis < right_dim:
                        right_value = _load_operand(
                            right_row + (right_start + channel_offsets * right_dim + right_axis) * right_col_stride,
                            active,
                            NEGATE_RIGHT,
                            work,
                        )
                        coefficient_value = tl.load(
                            path_coefficients + (left_axis * right_dim + right_axis) * output_dim + output_dim_offsets,
                            mask=active_output_dim,
                            other=0.0,
                        ).to(work)
                        projected += right_value[:, None] * coefficient_value[None, :]
                        right_axis += 1
                    path_accum += left_value[:, None] * projected
                    left_axis += 1
                if weight_offset >= 0:
                    weight_value = _load_operand(
                        weights_row + (weight_offset + channel_offsets) * weights_col_stride,
                        active,
                        NEGATE_WEIGHTS,
                        work,
                    )
                    path_accum = path_accum * weight_value[:, None]
                output_accum += path_accum

            if mode == MODE_UVU:
                if right_channels == 1:
                    path_accum = tl.zeros((BLOCK_CHANNELS, BLOCK_OUTPUT_DIM), dtype=work)
                    left_axis = 0
                    while left_axis < left_dim:
                        projected_single = tl.zeros((BLOCK_OUTPUT_DIM,), dtype=work)
                        right_axis = 0
                        while right_axis < right_dim:
                            right_value = _load_scalar(
                                right_row + (right_start + right_axis) * right_col_stride,
                                NEGATE_RIGHT,
                                work,
                            )
                            coefficient_value = tl.load(
                                path_coefficients
                                + (left_axis * right_dim + right_axis) * output_dim
                                + output_dim_offsets,
                                mask=active_output_dim,
                                other=0.0,
                            ).to(work)
                            projected_single += right_value * coefficient_value
                            right_axis += 1
                        left_value = _load_operand(
                            left_row + (left_start + channel_offsets * left_dim + left_axis) * left_col_stride,
                            active,
                            NEGATE_LEFT,
                            work,
                        )
                        path_accum += left_value[:, None] * projected_single[None, :]
                        left_axis += 1
                    if weight_offset >= 0:
                        weight_value = _load_operand(
                            weights_row + (weight_offset + channel_offsets) * weights_col_stride,
                            active,
                            NEGATE_WEIGHTS,
                            work,
                        )
                        path_accum = path_accum * weight_value[:, None]
                    output_accum += path_accum
                else:
                    right_axis = 0
                    while right_axis < right_dim:
                        projected_right = tl.zeros((BLOCK_CHANNELS,), dtype=work)
                        right_channel = 0
                        while right_channel < right_channels:
                            right_value = _load_scalar(
                                right_row + (right_start + right_channel * right_dim + right_axis) * right_col_stride,
                                NEGATE_RIGHT,
                                work,
                            )
                            if weight_offset >= 0:
                                weight_value = _load_operand(
                                    weights_row
                                    + (weight_offset + channel_offsets * right_channels + right_channel)
                                    * weights_col_stride,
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
                            left_value = _load_operand(
                                left_row + (left_start + channel_offsets * left_dim + left_axis) * left_col_stride,
                                active,
                                NEGATE_LEFT,
                                work,
                            )
                            coefficient_value = tl.load(
                                path_coefficients
                                + (left_axis * right_dim + right_axis) * output_dim
                                + output_dim_offsets,
                                mask=active_output_dim,
                                other=0.0,
                            ).to(work)
                            output_accum += (left_value * projected_right)[:, None] * coefficient_value[None, :]
                            left_axis += 1
                        right_axis += 1

            if mode == MODE_UVV:
                left_axis = 0
                while left_axis < left_dim:
                    projected_left = tl.zeros((BLOCK_CHANNELS,), dtype=work)
                    left_channel = 0
                    while left_channel < left_channels:
                        left_value = _load_scalar(
                            left_row + (left_start + left_channel * left_dim + left_axis) * left_col_stride,
                            NEGATE_LEFT,
                            work,
                        )
                        if weight_offset >= 0:
                            weight_value = _load_operand(
                                weights_row
                                + (weight_offset + left_channel * right_channels + channel_offsets)
                                * weights_col_stride,
                                active,
                                NEGATE_WEIGHTS,
                                work,
                            )
                            projected_left += weight_value * left_value
                        else:
                            projected_left += left_value
                        left_channel += 1
                    right_axis = 0
                    while right_axis < right_dim:
                        right_value = _load_operand(
                            right_row + (right_start + channel_offsets * right_dim + right_axis) * right_col_stride,
                            active,
                            NEGATE_RIGHT,
                            work,
                        )
                        coefficient_value = tl.load(
                            path_coefficients + (left_axis * right_dim + right_axis) * output_dim + output_dim_offsets,
                            mask=active_output_dim,
                            other=0.0,
                        ).to(work)
                        output_accum += (projected_left * right_value)[:, None] * coefficient_value[None, :]
                        right_axis += 1
                    left_axis += 1

            if mode == MODE_UVUV:
                path_accum = tl.zeros((BLOCK_CHANNELS, BLOCK_OUTPUT_DIM), dtype=work)
                if right_channels == 1:
                    left_axis = 0
                    while left_axis < left_dim:
                        projected_single = tl.zeros((BLOCK_OUTPUT_DIM,), dtype=work)
                        right_axis = 0
                        while right_axis < right_dim:
                            right_value = _load_scalar(
                                right_row + (right_start + right_axis) * right_col_stride,
                                NEGATE_RIGHT,
                                work,
                            )
                            coefficient_value = tl.load(
                                path_coefficients
                                + (left_axis * right_dim + right_axis) * output_dim
                                + output_dim_offsets,
                                mask=active_output_dim,
                                other=0.0,
                            ).to(work)
                            projected_single += right_value * coefficient_value
                            right_axis += 1
                        left_value = _load_operand(
                            left_row + (left_start + channel_offsets * left_dim + left_axis) * left_col_stride,
                            active,
                            NEGATE_LEFT,
                            work,
                        )
                        path_accum += left_value[:, None] * projected_single[None, :]
                        left_axis += 1
                else:
                    left_channel = channel_offsets // right_channels
                    right_channel = channel_offsets % right_channels
                    left_axis = 0
                    while left_axis < left_dim:
                        left_value = _load_operand(
                            left_row + (left_start + left_channel * left_dim + left_axis) * left_col_stride,
                            active,
                            NEGATE_LEFT,
                            work,
                        )
                        projected = tl.zeros((BLOCK_CHANNELS, BLOCK_OUTPUT_DIM), dtype=work)
                        right_axis = 0
                        while right_axis < right_dim:
                            right_value = _load_operand(
                                right_row + (right_start + right_channel * right_dim + right_axis) * right_col_stride,
                                active,
                                NEGATE_RIGHT,
                                work,
                            )
                            coefficient_value = tl.load(
                                path_coefficients
                                + (left_axis * right_dim + right_axis) * output_dim
                                + output_dim_offsets,
                                mask=active_output_dim,
                                other=0.0,
                            ).to(work)
                            projected += right_value[:, None] * coefficient_value[None, :]
                            right_axis += 1
                        path_accum += left_value[:, None] * projected
                        left_axis += 1
                if weight_offset >= 0:
                    weight_value = _load_operand(
                        weights_row + (weight_offset + channel_offsets) * weights_col_stride,
                        active,
                        NEGATE_WEIGHTS,
                        work,
                    )
                    path_accum = path_accum * weight_value[:, None]
                output_accum += path_accum

            if HAS_DENSE_MODE:
                if (mode == MODE_UVW) | (mode == MODE_UUW):
                    is_uvw = mode == MODE_UVW
                    pair_channels = (left_channels * right_channels) if is_uvw else left_channels
                    pair_start = 0
                    while pair_start < pair_channels:
                        pair_offsets = pair_start + pair_base
                        active_pairs = pair_offsets < pair_channels
                        pair_couplings = tl.zeros((BLOCK_PAIRS, BLOCK_OUTPUT_DIM), dtype=work)
                        if is_uvw and right_channels == 1:
                            left_axis = 0
                            while left_axis < left_dim:
                                projected_single = tl.zeros((BLOCK_OUTPUT_DIM,), dtype=work)
                                right_axis = 0
                                while right_axis < right_dim:
                                    right_value = _load_scalar(
                                        right_row + (right_start + right_axis) * right_col_stride,
                                        NEGATE_RIGHT,
                                        work,
                                    )
                                    coefficient_value = tl.load(
                                        path_coefficients
                                        + (left_axis * right_dim + right_axis) * output_dim
                                        + output_dim_offsets,
                                        mask=active_output_dim,
                                        other=0.0,
                                    ).to(work)
                                    projected_single += right_value * coefficient_value
                                    right_axis += 1
                                left_value = _load_operand(
                                    left_row + (left_start + pair_offsets * left_dim + left_axis) * left_col_stride,
                                    active_pairs,
                                    NEGATE_LEFT,
                                    work,
                                )
                                pair_couplings += left_value[:, None] * projected_single[None, :]
                                left_axis += 1
                        else:
                            left_channel = (pair_offsets // right_channels) if is_uvw else pair_offsets
                            right_channel = (pair_offsets % right_channels) if is_uvw else pair_offsets
                            left_axis = 0
                            while left_axis < left_dim:
                                left_value = _load_operand(
                                    left_row + (left_start + left_channel * left_dim + left_axis) * left_col_stride,
                                    active_pairs,
                                    NEGATE_LEFT,
                                    work,
                                )
                                projected_pairs = tl.zeros((BLOCK_PAIRS, BLOCK_OUTPUT_DIM), dtype=work)
                                right_axis = 0
                                while right_axis < right_dim:
                                    right_value = _load_operand(
                                        right_row
                                        + (right_start + right_channel * right_dim + right_axis) * right_col_stride,
                                        active_pairs,
                                        NEGATE_RIGHT,
                                        work,
                                    )
                                    coefficient_value = tl.load(
                                        path_coefficients
                                        + (left_axis * right_dim + right_axis) * output_dim
                                        + output_dim_offsets,
                                        mask=active_output_dim,
                                        other=0.0,
                                    ).to(work)
                                    projected_pairs += right_value[:, None] * coefficient_value[None, :]
                                    right_axis += 1
                                pair_couplings += left_value[:, None] * projected_pairs
                                left_axis += 1

                        if weight_offset >= 0:
                            weight_tile = _load_operand(
                                weights_row
                                + (weight_offset + pair_offsets[:, None] * output_channels + channel_offsets[None, :])
                                * weights_col_stride,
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
                            pair_sum = tl.sum(pair_couplings, axis=0)
                            output_accum += tl.where(channel_offsets[:, None] == 0, pair_sum[None, :], 0.0)
                        pair_start += BLOCK_PAIRS
            path_index += 1

        output_offset = (
            batch_index * output_batch_stride
            + output_start
            + channel_offsets[:, None] * output_dim
            + output_dim_offsets[None, :]
        )
        tl.store(output + output_offset, output_accum, mask=active[:, None] & active_output_dim[None, :])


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
    ),
)
def _plan_backward(
    upstream,
    left,
    right,
    weights,
    backward_tiles,
    backward_paths,
    packed_coefficients,
    grad_left,
    grad_right,
    grad_weights,
    batches,
    num_tiles,
    upstream_batch_stride,
    upstream_col_stride,
    left_batch_stride,
    left_col_stride,
    right_batch_stride,
    right_col_stride,
    weights_batch_stride,
    weights_col_stride,
    grad_left_batch_stride,
    grad_right_batch_stride,
    grad_weights_batch_stride,
    DOUBLE: tl.constexpr,
    NEGATE_UPSTREAM: tl.constexpr,
    NEGATE_LEFT: tl.constexpr,
    NEGATE_RIGHT: tl.constexpr,
    NEGATE_WEIGHTS: tl.constexpr,
    SINGLE_MODE: tl.constexpr,
    HAS_DENSE_MODE: tl.constexpr,
    NEED_LEFT: tl.constexpr,
    NEED_RIGHT: tl.constexpr,
    NEED_WEIGHTS: tl.constexpr,
    ATOMIC_GRAD_LEFT: tl.constexpr,
    ATOMIC_GRAD_WEIGHTS: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    BLOCK_LEFT_CHANNELS: tl.constexpr,
    BLOCK_OUTPUT_CHANNELS: tl.constexpr,
    BLOCK_LEFT_DIM: tl.constexpr,
    BLOCK_RIGHT_DIM: tl.constexpr,
) -> None:
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    batch_waves = tl.cdiv(tl.cast(batches, tl.int64), 32)
    total_tasks = batch_waves * num_tiles * 32
    left_channel_base = tl.arange(0, BLOCK_LEFT_CHANNELS)
    output_channel_base = tl.arange(0, BLOCK_OUTPUT_CHANNELS)
    left_dim_base = tl.arange(0, BLOCK_LEFT_DIM)
    right_dim_base = tl.arange(0, BLOCK_RIGHT_DIM)
    dense_dim_base = tl.arange(0, 16)

    program = tl.program_id(0).to(tl.int64)
    num_programs = tl.num_programs(0).to(tl.int64)

    for task in range(program, total_tasks, num_programs):
        remainder = task % (num_tiles * 32)
        wave = task // (num_tiles * 32)
        tile_index = (remainder // 32).to(tl.int32)
        raw_batch = wave * 32 + (remainder % 32)
        active_batch = raw_batch < batches
        batch_index = tl.minimum(raw_batch, batches - 1)
        grad_weights_row_offset = 0 if ATOMIC_GRAD_WEIGHTS else batch_index * grad_weights_batch_stride

        tile_descriptor = backward_tiles + tile_index * 6
        left_start = tl.load(tile_descriptor + 0)
        left_channel_start = tl.load(tile_descriptor + 1)
        left_channels = tl.load(tile_descriptor + 2)
        left_dim = tl.load(tile_descriptor + 3)
        path_begin = tl.load(tile_descriptor + 4)
        path_end = tl.where(active_batch, tl.load(tile_descriptor + 5), path_begin)

        left_channel_offsets = left_channel_start + left_channel_base
        active = (left_channel_offsets < left_channels) & active_batch

        left_row = left + batch_index * left_batch_stride
        right_row = right + batch_index * right_batch_stride
        weights_row = weights + batch_index * weights_batch_stride
        upstream_row = upstream + batch_index * upstream_batch_stride

        left_dim_start = 0
        while left_dim_start < left_dim:
            left_dim_offsets = left_dim_start + left_dim_base
            active_left_dim = left_dim_offsets < left_dim
            first_left_tile = left_dim_start == 0
            grad_left_accum = tl.zeros((BLOCK_LEFT_CHANNELS, BLOCK_LEFT_DIM), dtype=work)

            path_index = path_begin
            while path_index < path_end:
                path_descriptor = backward_paths + path_index * 12
                right_start = tl.load(path_descriptor + 3)
                right_channels = tl.load(path_descriptor + 4)
                right_dim = tl.load(path_descriptor + 5)
                output_start = tl.load(path_descriptor + 6)
                output_channels = tl.load(path_descriptor + 7)
                output_dim = tl.load(path_descriptor + 8)
                coefficients_offset = tl.load(path_descriptor + 9)
                weight_offset = tl.load(path_descriptor + 10)
                if SINGLE_MODE >= 0:
                    mode = SINGLE_MODE
                else:
                    mode = tl.load(path_descriptor + 11)
                path_coefficients = packed_coefficients + coefficients_offset

                if mode == MODE_UUU:
                    if NEED_LEFT or NEED_WEIGHTS:
                        unweighted_grad_left = tl.zeros((BLOCK_LEFT_CHANNELS, BLOCK_LEFT_DIM), dtype=work)
                        output_axis = 0
                        while output_axis < output_dim:
                            upstream_value = _load_operand(
                                upstream_row
                                + (output_start + left_channel_offsets * output_dim + output_axis)
                                * upstream_col_stride,
                                active,
                                NEGATE_UPSTREAM,
                                work,
                            )
                            right_axis = 0
                            while right_axis < right_dim:
                                right_value = _load_operand(
                                    right_row
                                    + (right_start + left_channel_offsets * right_dim + right_axis) * right_col_stride,
                                    active,
                                    NEGATE_RIGHT,
                                    work,
                                )
                                coefficient_column = tl.load(
                                    path_coefficients
                                    + (left_dim_offsets * right_dim + right_axis) * output_dim
                                    + output_axis,
                                    mask=active_left_dim,
                                    other=0.0,
                                ).to(work)
                                unweighted_grad_left += (upstream_value * right_value)[:, None] * coefficient_column[
                                    None, :
                                ]
                                right_axis += 1
                            output_axis += 1

                        if NEED_WEIGHTS:
                            if weight_offset >= 0:
                                left_matrix = _load_operand(
                                    left_row
                                    + (
                                        left_start
                                        + left_channel_offsets[:, None] * left_dim
                                        + left_dim_offsets[None, :]
                                    )
                                    * left_col_stride,
                                    active[:, None] & active_left_dim[None, :],
                                    NEGATE_LEFT,
                                    work,
                                )
                                grad_weights_value = tl.sum(left_matrix * unweighted_grad_left, axis=1)
                                grad_weights_offset = grad_weights_row_offset + weight_offset + left_channel_offsets
                                if ATOMIC_GRAD_WEIGHTS:
                                    tl.atomic_add(grad_weights + grad_weights_offset, grad_weights_value, mask=active)
                                else:
                                    prev_gw = tl.load(
                                        grad_weights + grad_weights_offset,
                                        mask=active & (~first_left_tile),
                                        other=0.0,
                                    ).to(work)
                                    tl.store(
                                        grad_weights + grad_weights_offset,
                                        prev_gw + grad_weights_value,
                                        mask=active,
                                    )

                        if NEED_LEFT:
                            if weight_offset >= 0:
                                weight_value = _load_operand(
                                    weights_row + (weight_offset + left_channel_offsets) * weights_col_stride,
                                    active,
                                    NEGATE_WEIGHTS,
                                    work,
                                )
                                grad_left_accum += unweighted_grad_left * weight_value[:, None]
                            else:
                                grad_left_accum += unweighted_grad_left

                    if NEED_RIGHT:
                        if first_left_tile:
                            if weight_offset >= 0:
                                weight_value_r = _load_operand(
                                    weights_row + (weight_offset + left_channel_offsets) * weights_col_stride,
                                    active,
                                    NEGATE_WEIGHTS,
                                    work,
                                )
                            else:
                                weight_value_r = tl.full((BLOCK_LEFT_CHANNELS,), 1.0, dtype=work)
                            right_dim_start = 0
                            while right_dim_start < right_dim:
                                right_dim_offsets = right_dim_start + right_dim_base
                                active_right_dim = right_dim_offsets < right_dim
                                unweighted_grad_right = tl.zeros((BLOCK_LEFT_CHANNELS, BLOCK_RIGHT_DIM), dtype=work)
                                output_axis = 0
                                while output_axis < output_dim:
                                    upstream_value = _load_operand(
                                        upstream_row
                                        + (output_start + left_channel_offsets * output_dim + output_axis)
                                        * upstream_col_stride,
                                        active,
                                        NEGATE_UPSTREAM,
                                        work,
                                    )
                                    left_axis = 0
                                    while left_axis < left_dim:
                                        left_value = _load_operand(
                                            left_row
                                            + (left_start + left_channel_offsets * left_dim + left_axis)
                                            * left_col_stride,
                                            active,
                                            NEGATE_LEFT,
                                            work,
                                        )
                                        coefficient_row = tl.load(
                                            path_coefficients
                                            + (left_axis * right_dim + right_dim_offsets) * output_dim
                                            + output_axis,
                                            mask=active_right_dim,
                                            other=0.0,
                                        ).to(work)
                                        unweighted_grad_right += (upstream_value * left_value)[
                                            :, None
                                        ] * coefficient_row[None, :]
                                        left_axis += 1
                                    output_axis += 1
                                if weight_offset >= 0:
                                    unweighted_grad_right = unweighted_grad_right * weight_value_r[:, None]
                                grad_right_offset = (
                                    batch_index * grad_right_batch_stride
                                    + right_start
                                    + left_channel_offsets[:, None] * right_dim
                                    + right_dim_offsets[None, :]
                                )
                                tl.atomic_add(
                                    grad_right + grad_right_offset,
                                    unweighted_grad_right,
                                    mask=active[:, None] & active_right_dim[None, :],
                                )
                                right_dim_start += BLOCK_RIGHT_DIM

                if mode == MODE_UVU:
                    if NEED_RIGHT or NEED_WEIGHTS:
                        if first_left_tile:
                            right_dim_start = 0
                            while right_dim_start < right_dim:
                                right_dim_offsets = right_dim_start + right_dim_base
                                active_right_dim = right_dim_offsets < right_dim
                                projected_upstream = tl.zeros((BLOCK_LEFT_CHANNELS, BLOCK_RIGHT_DIM), dtype=work)
                                output_axis = 0
                                while output_axis < output_dim:
                                    upstream_value = _load_operand(
                                        upstream_row
                                        + (output_start + left_channel_offsets * output_dim + output_axis)
                                        * upstream_col_stride,
                                        active,
                                        NEGATE_UPSTREAM,
                                        work,
                                    )
                                    left_axis = 0
                                    while left_axis < left_dim:
                                        left_value = _load_operand(
                                            left_row
                                            + (left_start + left_channel_offsets * left_dim + left_axis)
                                            * left_col_stride,
                                            active,
                                            NEGATE_LEFT,
                                            work,
                                        )
                                        coefficient_row = tl.load(
                                            path_coefficients
                                            + (left_axis * right_dim + right_dim_offsets) * output_dim
                                            + output_axis,
                                            mask=active_right_dim,
                                            other=0.0,
                                        ).to(work)
                                        projected_upstream += (upstream_value * left_value)[:, None] * coefficient_row[
                                            None, :
                                        ]
                                        left_axis += 1
                                    output_axis += 1
                                right_channel = 0
                                while right_channel < right_channels:
                                    if NEED_WEIGHTS:
                                        if weight_offset >= 0:
                                            right_vector = _load_operand(
                                                right_row
                                                + (right_start + right_channel * right_dim + right_dim_offsets)
                                                * right_col_stride,
                                                active_right_dim,
                                                NEGATE_RIGHT,
                                                work,
                                            )
                                            grad_weights_value = tl.sum(
                                                projected_upstream * right_vector[None, :], axis=1
                                            )
                                            grad_weights_offset = (
                                                grad_weights_row_offset
                                                + weight_offset
                                                + left_channel_offsets * right_channels
                                                + right_channel
                                            )
                                            if ATOMIC_GRAD_WEIGHTS:
                                                tl.atomic_add(
                                                    grad_weights + grad_weights_offset,
                                                    grad_weights_value,
                                                    mask=active,
                                                )
                                            else:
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
                                        if weight_offset >= 0:
                                            weight_value = _load_operand(
                                                weights_row
                                                + (
                                                    weight_offset
                                                    + left_channel_offsets * right_channels
                                                    + right_channel
                                                )
                                                * weights_col_stride,
                                                active,
                                                NEGATE_WEIGHTS,
                                                work,
                                            )
                                            grad_right_channel = tl.sum(
                                                projected_upstream * weight_value[:, None], axis=0
                                            )
                                        else:
                                            grad_right_channel = tl.sum(projected_upstream, axis=0)
                                        tl.atomic_add(
                                            grad_right
                                            + batch_index * grad_right_batch_stride
                                            + right_start
                                            + right_channel * right_dim
                                            + right_dim_offsets,
                                            grad_right_channel,
                                            mask=active_right_dim,
                                        )
                                    right_channel += 1
                                right_dim_start += BLOCK_RIGHT_DIM

                    if NEED_LEFT:
                        right_axis = 0
                        while right_axis < right_dim:
                            projected_right = tl.zeros((BLOCK_LEFT_CHANNELS,), dtype=work)
                            right_channel = 0
                            while right_channel < right_channels:
                                right_value = _load_scalar(
                                    right_row
                                    + (right_start + right_channel * right_dim + right_axis) * right_col_stride,
                                    NEGATE_RIGHT,
                                    work,
                                )
                                if weight_offset >= 0:
                                    weight_value = _load_operand(
                                        weights_row
                                        + (weight_offset + left_channel_offsets * right_channels + right_channel)
                                        * weights_col_stride,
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
                                upstream_value = _load_operand(
                                    upstream_row
                                    + (output_start + left_channel_offsets * output_dim + output_axis)
                                    * upstream_col_stride,
                                    active,
                                    NEGATE_UPSTREAM,
                                    work,
                                )
                                coefficient_column = tl.load(
                                    path_coefficients
                                    + (left_dim_offsets * right_dim + right_axis) * output_dim
                                    + output_axis,
                                    mask=active_left_dim,
                                    other=0.0,
                                ).to(work)
                                grad_left_accum += (projected_right * upstream_value)[:, None] * coefficient_column[
                                    None, :
                                ]
                                output_axis += 1
                            right_axis += 1

                if mode == MODE_UVV:
                    left_matrix = _load_operand(
                        left_row
                        + (left_start + left_channel_offsets[:, None] * left_dim + left_dim_offsets[None, :])
                        * left_col_stride,
                        active[:, None] & active_left_dim[None, :],
                        NEGATE_LEFT,
                        work,
                    )
                    right_channel = 0
                    while right_channel < right_channels:
                        projected_channel = tl.zeros((BLOCK_LEFT_DIM,), dtype=work)
                        output_axis = 0
                        while output_axis < output_dim:
                            upstream_scalar = _load_scalar(
                                upstream_row
                                + (output_start + right_channel * output_dim + output_axis) * upstream_col_stride,
                                NEGATE_UPSTREAM,
                                work,
                            )
                            right_axis = 0
                            while right_axis < right_dim:
                                right_value = _load_scalar(
                                    right_row
                                    + (right_start + right_channel * right_dim + right_axis) * right_col_stride,
                                    NEGATE_RIGHT,
                                    work,
                                )
                                coefficient_column = tl.load(
                                    path_coefficients
                                    + (left_dim_offsets * right_dim + right_axis) * output_dim
                                    + output_axis,
                                    mask=active_left_dim,
                                    other=0.0,
                                ).to(work)
                                projected_channel += (upstream_scalar * right_value) * coefficient_column
                                right_axis += 1
                            output_axis += 1

                        if NEED_WEIGHTS:
                            if weight_offset >= 0:
                                grad_weights_value = tl.sum(left_matrix * projected_channel[None, :], axis=1)
                                grad_weights_offset = (
                                    grad_weights_row_offset
                                    + weight_offset
                                    + left_channel_offsets * right_channels
                                    + right_channel
                                )
                                if ATOMIC_GRAD_WEIGHTS:
                                    tl.atomic_add(grad_weights + grad_weights_offset, grad_weights_value, mask=active)
                                else:
                                    prev_gw = tl.load(
                                        grad_weights + grad_weights_offset,
                                        mask=active & (~first_left_tile),
                                        other=0.0,
                                    ).to(work)
                                    tl.store(
                                        grad_weights + grad_weights_offset,
                                        prev_gw + grad_weights_value,
                                        mask=active,
                                    )

                        if weight_offset >= 0:
                            weight_value = _load_operand(
                                weights_row
                                + (weight_offset + left_channel_offsets * right_channels + right_channel)
                                * weights_col_stride,
                                active,
                                NEGATE_WEIGHTS,
                                work,
                            )
                        else:
                            weight_value = tl.where(active, 1.0, 0.0).to(work)

                        if NEED_LEFT:
                            grad_left_accum += weight_value[:, None] * projected_channel[None, :]

                        if NEED_RIGHT:
                            weighted_left = tl.sum(left_matrix * weight_value[:, None], axis=0)
                            right_dim_start = 0
                            while right_dim_start < right_dim:
                                right_dim_offsets = right_dim_start + right_dim_base
                                active_right_dim = right_dim_offsets < right_dim
                                grad_right_channel = tl.zeros((BLOCK_RIGHT_DIM,), dtype=work)
                                output_axis = 0
                                while output_axis < output_dim:
                                    upstream_scalar = _load_scalar(
                                        upstream_row
                                        + (output_start + right_channel * output_dim + output_axis)
                                        * upstream_col_stride,
                                        NEGATE_UPSTREAM,
                                        work,
                                    )
                                    coefficient_matrix = tl.load(
                                        path_coefficients
                                        + (left_dim_offsets[:, None] * right_dim + right_dim_offsets[None, :])
                                        * output_dim
                                        + output_axis,
                                        mask=active_left_dim[:, None] & active_right_dim[None, :],
                                        other=0.0,
                                    ).to(work)
                                    grad_right_channel += upstream_scalar * tl.sum(
                                        weighted_left[:, None] * coefficient_matrix,
                                        axis=0,
                                    )
                                    output_axis += 1
                                tl.atomic_add(
                                    grad_right
                                    + batch_index * grad_right_batch_stride
                                    + right_start
                                    + right_channel * right_dim
                                    + right_dim_offsets,
                                    grad_right_channel,
                                    mask=active_right_dim,
                                )
                                right_dim_start += BLOCK_RIGHT_DIM
                        right_channel += 1

                if mode == MODE_UVUV:
                    right_channel = 0
                    while right_channel < right_channels:
                        if NEED_LEFT or NEED_RIGHT:
                            if weight_offset >= 0:
                                weight_value = _load_operand(
                                    weights_row
                                    + (weight_offset + left_channel_offsets * right_channels + right_channel)
                                    * weights_col_stride,
                                    active,
                                    NEGATE_WEIGHTS,
                                    work,
                                )
                            else:
                                weight_value = tl.full((BLOCK_LEFT_CHANNELS,), 1.0, dtype=work)
                        else:
                            weight_value = tl.full((BLOCK_LEFT_CHANNELS,), 1.0, dtype=work)

                        if NEED_RIGHT or NEED_WEIGHTS:
                            if first_left_tile:
                                right_dim_start = 0
                                while right_dim_start < right_dim:
                                    right_dim_offsets = right_dim_start + right_dim_base
                                    active_right_dim = right_dim_offsets < right_dim
                                    projected_upstream = tl.zeros((BLOCK_LEFT_CHANNELS, BLOCK_RIGHT_DIM), dtype=work)
                                    output_axis = 0
                                    while output_axis < output_dim:
                                        upstream_value = _load_operand(
                                            upstream_row
                                            + (
                                                output_start
                                                + (left_channel_offsets * right_channels + right_channel) * output_dim
                                                + output_axis
                                            )
                                            * upstream_col_stride,
                                            active,
                                            NEGATE_UPSTREAM,
                                            work,
                                        )
                                        left_axis = 0
                                        while left_axis < left_dim:
                                            left_value = _load_operand(
                                                left_row
                                                + (left_start + left_channel_offsets * left_dim + left_axis)
                                                * left_col_stride,
                                                active,
                                                NEGATE_LEFT,
                                                work,
                                            )
                                            coefficient_row = tl.load(
                                                path_coefficients
                                                + (left_axis * right_dim + right_dim_offsets) * output_dim
                                                + output_axis,
                                                mask=active_right_dim,
                                                other=0.0,
                                            ).to(work)
                                            projected_upstream += (upstream_value * left_value)[
                                                :, None
                                            ] * coefficient_row[None, :]
                                            left_axis += 1
                                        output_axis += 1

                                    if NEED_WEIGHTS:
                                        if weight_offset >= 0:
                                            right_vector = _load_operand(
                                                right_row
                                                + (right_start + right_channel * right_dim + right_dim_offsets)
                                                * right_col_stride,
                                                active_right_dim,
                                                NEGATE_RIGHT,
                                                work,
                                            )
                                            grad_weights_value = tl.sum(
                                                projected_upstream * right_vector[None, :], axis=1
                                            )
                                            grad_weights_offset = (
                                                grad_weights_row_offset
                                                + weight_offset
                                                + left_channel_offsets * right_channels
                                                + right_channel
                                            )
                                            if ATOMIC_GRAD_WEIGHTS:
                                                tl.atomic_add(
                                                    grad_weights + grad_weights_offset,
                                                    grad_weights_value,
                                                    mask=active,
                                                )
                                            else:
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
                                            (
                                                projected_upstream * weight_value[:, None]
                                                if weight_offset >= 0
                                                else projected_upstream
                                            ),
                                            axis=0,
                                        )
                                        tl.atomic_add(
                                            grad_right
                                            + batch_index * grad_right_batch_stride
                                            + right_start
                                            + right_channel * right_dim
                                            + right_dim_offsets,
                                            grad_right_channel,
                                            mask=active_right_dim,
                                        )
                                    right_dim_start += BLOCK_RIGHT_DIM

                        if NEED_LEFT:
                            right_axis = 0
                            while right_axis < right_dim:
                                right_value = _load_scalar(
                                    right_row
                                    + (right_start + right_channel * right_dim + right_axis) * right_col_stride,
                                    NEGATE_RIGHT,
                                    work,
                                )
                                weighted_right = (
                                    weight_value * right_value
                                    if weight_offset >= 0
                                    else tl.full((BLOCK_LEFT_CHANNELS,), right_value, dtype=work)
                                )
                                output_axis = 0
                                while output_axis < output_dim:
                                    upstream_value = _load_operand(
                                        upstream_row
                                        + (
                                            output_start
                                            + (left_channel_offsets * right_channels + right_channel) * output_dim
                                            + output_axis
                                        )
                                        * upstream_col_stride,
                                        active,
                                        NEGATE_UPSTREAM,
                                        work,
                                    )
                                    coefficient_column = tl.load(
                                        path_coefficients
                                        + (left_dim_offsets * right_dim + right_axis) * output_dim
                                        + output_axis,
                                        mask=active_left_dim,
                                        other=0.0,
                                    ).to(work)
                                    grad_left_accum += (weighted_right * upstream_value)[:, None] * coefficient_column[
                                        None, :
                                    ]
                                    output_axis += 1
                                right_axis += 1
                        right_channel += 1

                if HAS_DENSE_MODE:
                    if (mode == MODE_UVW) | (mode == MODE_UUW):
                        is_uvw = mode == MODE_UVW
                        right_channel_limit = right_channels if is_uvw else 1
                        right_channel_index = 0
                        while right_channel_index < right_channel_limit:
                            right_channel_vector = (
                                tl.full((BLOCK_LEFT_CHANNELS,), right_channel_index, dtype=tl.int32)
                                if is_uvw
                                else left_channel_offsets
                            )
                            pair_offsets = (
                                (left_channel_offsets * right_channels + right_channel_index)
                                if is_uvw
                                else left_channel_offsets
                            )

                            output_dim_start = 0
                            while output_dim_start < output_dim:
                                output_dim_16 = output_dim_start + dense_dim_base
                                active_output_dim_16 = output_dim_16 < output_dim
                                chunk_limit = tl.minimum(output_dim - output_dim_start, 16)

                                pair_couplings = tl.zeros((BLOCK_LEFT_CHANNELS, 16), dtype=work)
                                if NEED_WEIGHTS:
                                    if first_left_tile and weight_offset >= 0:
                                        left_axis = 0
                                        while left_axis < left_dim:
                                            left_value = _load_operand(
                                                left_row
                                                + (left_start + left_channel_offsets * left_dim + left_axis)
                                                * left_col_stride,
                                                active,
                                                NEGATE_LEFT,
                                                work,
                                            )
                                            projected_pairs = tl.zeros((BLOCK_LEFT_CHANNELS, 16), dtype=work)
                                            right_axis = 0
                                            while right_axis < right_dim:
                                                right_value = _load_operand(
                                                    right_row
                                                    + (right_start + right_channel_vector * right_dim + right_axis)
                                                    * right_col_stride,
                                                    active,
                                                    NEGATE_RIGHT,
                                                    work,
                                                )
                                                coefficient_value = tl.load(
                                                    path_coefficients
                                                    + (left_axis * right_dim + right_axis) * output_dim
                                                    + output_dim_16,
                                                    mask=active_output_dim_16,
                                                    other=0.0,
                                                ).to(work)
                                                projected_pairs += right_value[:, None] * coefficient_value[None, :]
                                                right_axis += 1
                                            pair_couplings += left_value[:, None] * projected_pairs
                                            left_axis += 1

                                grad_pair_couplings = tl.zeros((BLOCK_LEFT_CHANNELS, 16), dtype=work)
                                if weight_offset >= 0:
                                    output_channel_start = 0
                                    while output_channel_start < output_channels:
                                        output_channel_offsets = output_channel_start + output_channel_base
                                        active_output_channels = output_channel_offsets < output_channels
                                        upstream_tile = _load_operand(
                                            upstream_row
                                            + (
                                                output_start
                                                + output_channel_offsets[:, None] * output_dim
                                                + output_dim_16[None, :]
                                            )
                                            * upstream_col_stride,
                                            active_output_channels[:, None] & active_output_dim_16[None, :],
                                            NEGATE_UPSTREAM,
                                            work,
                                        )
                                        if NEED_WEIGHTS:
                                            if first_left_tile:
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
                                                grad_weights_offset = (
                                                    grad_weights_row_offset
                                                    + weight_offset
                                                    + pair_offsets[:, None] * output_channels
                                                    + output_channel_offsets[None, :]
                                                )
                                                active_store = active[:, None] & active_output_channels[None, :]
                                                if ATOMIC_GRAD_WEIGHTS:
                                                    tl.atomic_add(
                                                        grad_weights + grad_weights_offset,
                                                        grad_weights_tile,
                                                        mask=active_store,
                                                    )
                                                else:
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
                                        if NEED_LEFT or NEED_RIGHT:
                                            weight_tile = _load_operand(
                                                weights_row
                                                + (
                                                    weight_offset
                                                    + pair_offsets[:, None] * output_channels
                                                    + output_channel_offsets[None, :]
                                                )
                                                * weights_col_stride,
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
                                    if NEED_LEFT or NEED_RIGHT:
                                        upstream_vector = _load_operand(
                                            upstream_row + (output_start + output_dim_16) * upstream_col_stride,
                                            active_output_dim_16,
                                            NEGATE_UPSTREAM,
                                            work,
                                        )
                                        grad_pair_couplings = tl.where(active[:, None], upstream_vector[None, :], 0.0)

                                if NEED_LEFT:
                                    local_out = 0
                                    while local_out < chunk_limit:
                                        output_axis = output_dim_start + local_out
                                        grad_pair_slice = tl.sum(
                                            tl.where(dense_dim_base[None, :] == local_out, grad_pair_couplings, 0.0),
                                            axis=1,
                                        )
                                        right_axis = 0
                                        while right_axis < right_dim:
                                            right_value = _load_operand(
                                                right_row
                                                + (right_start + right_channel_vector * right_dim + right_axis)
                                                * right_col_stride,
                                                active,
                                                NEGATE_RIGHT,
                                                work,
                                            )
                                            coefficient_column = tl.load(
                                                path_coefficients
                                                + (left_dim_offsets * right_dim + right_axis) * output_dim
                                                + output_axis,
                                                mask=active_left_dim,
                                                other=0.0,
                                            ).to(work)
                                            grad_left_accum += (grad_pair_slice * right_value)[
                                                :, None
                                            ] * coefficient_column[None, :]
                                            right_axis += 1
                                        local_out += 1

                                if NEED_RIGHT:
                                    if first_left_tile:
                                        right_dim_start = 0
                                        while right_dim_start < right_dim:
                                            right_dim_offsets = right_dim_start + right_dim_base
                                            active_right_dim = right_dim_offsets < right_dim
                                            grad_right_accum = tl.zeros(
                                                (BLOCK_LEFT_CHANNELS, BLOCK_RIGHT_DIM), dtype=work
                                            )
                                            local_out = 0
                                            while local_out < chunk_limit:
                                                output_axis = output_dim_start + local_out
                                                grad_pair_slice = tl.sum(
                                                    tl.where(
                                                        dense_dim_base[None, :] == local_out,
                                                        grad_pair_couplings,
                                                        0.0,
                                                    ),
                                                    axis=1,
                                                )
                                                left_axis = 0
                                                while left_axis < left_dim:
                                                    left_value = _load_operand(
                                                        left_row
                                                        + (left_start + left_channel_offsets * left_dim + left_axis)
                                                        * left_col_stride,
                                                        active,
                                                        NEGATE_LEFT,
                                                        work,
                                                    )
                                                    coefficient_row = tl.load(
                                                        path_coefficients
                                                        + (left_axis * right_dim + right_dim_offsets) * output_dim
                                                        + output_axis,
                                                        mask=active_right_dim,
                                                        other=0.0,
                                                    ).to(work)
                                                    grad_right_accum += (grad_pair_slice * left_value)[
                                                        :, None
                                                    ] * coefficient_row[None, :]
                                                    left_axis += 1
                                                local_out += 1

                                            if is_uvw:
                                                grad_right_reduced = tl.sum(grad_right_accum, axis=0)
                                                tl.atomic_add(
                                                    grad_right
                                                    + batch_index * grad_right_batch_stride
                                                    + right_start
                                                    + right_channel_index * right_dim
                                                    + right_dim_offsets,
                                                    grad_right_reduced,
                                                    mask=active_right_dim,
                                                )
                                            else:
                                                tl.atomic_add(
                                                    grad_right
                                                    + batch_index * grad_right_batch_stride
                                                    + right_start
                                                    + left_channel_offsets[:, None] * right_dim
                                                    + right_dim_offsets[None, :],
                                                    grad_right_accum,
                                                    mask=active[:, None] & active_right_dim[None, :],
                                                )
                                            right_dim_start += BLOCK_RIGHT_DIM
                                output_dim_start += 16
                            right_channel_index += 1
                path_index += 1

            if NEED_LEFT:
                grad_left_offset = (
                    batch_index * grad_left_batch_stride
                    + left_start
                    + left_channel_offsets[:, None] * left_dim
                    + left_dim_offsets[None, :]
                )
                active_store = active[:, None] & active_left_dim[None, :]
                if ATOMIC_GRAD_LEFT:
                    tl.atomic_add(grad_left + grad_left_offset, grad_left_accum, mask=active_store)
                else:
                    tl.store(grad_left + grad_left_offset, grad_left_accum, mask=active_store)
            left_dim_start += BLOCK_LEFT_DIM
