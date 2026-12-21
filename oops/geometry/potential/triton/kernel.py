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

from oops.core.triton import negate_float_bits


@triton.jit
def _decode_scalar_row_offset(row, TAIL_SHAPE, STRIDES, RANK: tl.constexpr):
    if RANK == 1:
        return row * STRIDES[0]
    offset = tl.cast(0, tl.int64)
    remaining = row
    for axis in tl.static_range(RANK - 1, 0, -1):
        extent = TAIL_SHAPE[axis - 1]
        offset += (remaining % extent) * STRIDES[axis]
        remaining = remaining // extent
    return offset + remaining * STRIDES[0]


@triton.jit
def _load_broadcast_scalar(ptr, NEGATE: tl.constexpr, BLOCK_ELEMENTS: tl.constexpr):
    loaded = tl.load(ptr)
    if NEGATE:
        loaded = negate_float_bits(loaded)
    return tl.broadcast_to(loaded, [BLOCK_ELEMENTS])


@triton.jit
def _load_tile_operand(
    ptr, scalar_value, index_int64, strided_offset, active, MODE: tl.constexpr, NEGATE: tl.constexpr
):
    if MODE == 0:
        return scalar_value
    loaded = tl.load(ptr + (index_int64 if MODE == 1 else strided_offset), active, 0.0)
    if NEGATE:
        loaded = negate_float_bits(loaded)
    return loaded


@triton.jit
def _atomic_add_coalesced_grad(grad_ptr, offset, grad, active, BLOCK_ELEMENTS: tl.constexpr):
    groups: tl.constexpr = BLOCK_ELEMENTS // 32
    offset_2d = tl.reshape(offset, (groups, 32))
    grad_2d = tl.reshape(grad, (groups, 32))
    active_2d = tl.reshape(active, (groups, 32))
    sentinel_max: tl.constexpr = (1 << 62) - 1
    min_offset = tl.min(tl.where(active_2d, offset_2d, sentinel_max), axis=1)
    max_offset = tl.max(tl.where(active_2d, offset_2d, -1), axis=1)
    warp_uniform = (min_offset <= max_offset) & (min_offset == max_offset)
    warp_sum = tl.sum(grad_2d, axis=1)

    tile_min = tl.min(min_offset, axis=0)
    tile_max = tl.max(max_offset, axis=0)
    if (tile_min <= tile_max) & (tile_min == tile_max):
        tl.atomic_add(grad_ptr + tile_min, tl.sum(warp_sum, axis=0))
    else:
        lane0 = tl.arange(0, 32)[None, :] == 0
        emit_mask = tl.where(warp_uniform[:, None], lane0, active_2d)
        emit_offset = tl.where(warp_uniform[:, None], min_offset[:, None], offset_2d)
        emit_grad = tl.where(warp_uniform[:, None], warp_sum[:, None], grad_2d)
        tl.atomic_add(grad_ptr + emit_offset, emit_grad, mask=emit_mask)


@triton.jit
def _accumulate_tile_grad(
    grad_ptr,
    index_int64,
    grad_offset,
    grad,
    scalar_acc,
    vec_acc,
    active,
    REDUCE: tl.constexpr,
    SOURCE_DTYPE: tl.constexpr,
    BLOCK_ELEMENTS: tl.constexpr,
):
    # REDUCE: 0=off, 1=direct store, 2=scalar sum, 3=strided atomic, 4=warp-coalesced atomic, 5=step-invariant vec sum
    if REDUCE == 1:
        tl.store(grad_ptr + index_int64, grad.to(SOURCE_DTYPE), active)
    elif REDUCE == 2:
        scalar_acc += tl.sum(grad, axis=0)
    elif REDUCE == 3:
        tl.atomic_add(grad_ptr + grad_offset, grad, mask=active)
    elif REDUCE == 4:
        _atomic_add_coalesced_grad(grad_ptr, grad_offset, grad, active, BLOCK_ELEMENTS)
    elif REDUCE == 5:
        vec_acc += grad
    return scalar_acc, vec_acc


@triton.jit
def _flush_reduced_grad(grad_ptr, col_offset, first_active, scalar_acc, vec_acc, REDUCE: tl.constexpr):
    if REDUCE == 2:
        tl.atomic_add(grad_ptr, scalar_acc)
    elif REDUCE == 5:
        tl.atomic_add(grad_ptr + col_offset, vec_acc, mask=first_active)


@triton.jit
def _evaluate_linear_flat_bottom_forward(
    raw_value,
    raw_slope,
    raw_lower_bound,
    raw_upper_bound,
    IS_DERIVATIVE: tl.constexpr,
    DOUBLE: tl.constexpr,
):
    source_dtype: tl.constexpr = raw_value.dtype
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    above = raw_value > raw_upper_bound
    below = (raw_value < raw_lower_bound) & (~above)
    zero = tl.full(raw_value.shape, 0.0, source_dtype)
    if IS_DERIVATIVE:
        return tl.where(above, raw_slope, tl.where(below, negate_float_bits(raw_slope), zero))
    value = raw_value.to(work)
    slope = raw_slope.to(work)
    lower_bound = raw_lower_bound.to(work)
    upper_bound = raw_upper_bound.to(work)
    above_difference = (value - upper_bound).to(source_dtype).to(work)
    below_difference = (lower_bound - value).to(source_dtype).to(work)
    return tl.where(
        above,
        (slope * above_difference).to(source_dtype),
        tl.where(below, (slope * below_difference).to(source_dtype), zero),
    )


@triton.jit
def _evaluate_linear_flat_bottom_energy_backward(
    raw_value,
    raw_slope,
    raw_lower_bound,
    raw_upper_bound,
    raw_upstream,
    active,
    NEED_VALUE: tl.constexpr,
    NEED_SLOPE: tl.constexpr,
    NEED_LOWER_BOUND: tl.constexpr,
    NEED_UPPER_BOUND: tl.constexpr,
    DOUBLE: tl.constexpr,
):
    source_dtype: tl.constexpr = raw_value.dtype
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    above = active & (raw_value > raw_upper_bound)
    below = active & (raw_value < raw_lower_bound) & (~above)

    value = raw_value.to(work)
    slope = raw_slope.to(work)
    lower_bound = raw_lower_bound.to(work)
    upper_bound = raw_upper_bound.to(work)
    upstream = raw_upstream.to(work)
    zero = tl.full(value.shape, 0.0, work)

    grad_difference = (
        (upstream * slope).to(source_dtype).to(work) if (NEED_VALUE or NEED_LOWER_BOUND or NEED_UPPER_BOUND) else zero
    )
    grad_value = tl.where(above, grad_difference, tl.where(below, -grad_difference, zero)) if NEED_VALUE else zero
    grad_lower_bound = tl.where(below, grad_difference, zero) if NEED_LOWER_BOUND else zero
    grad_upper_bound = tl.where(above, -grad_difference, zero) if NEED_UPPER_BOUND else zero

    if NEED_SLOPE:
        above_difference = (value - upper_bound).to(source_dtype).to(work)
        below_difference = (lower_bound - value).to(source_dtype).to(work)
        grad_slope = tl.where(
            above,
            (upstream * above_difference).to(source_dtype).to(work),
            tl.where(below, (upstream * below_difference).to(source_dtype).to(work), zero),
        )
    else:
        grad_slope = zero
    return grad_value, grad_slope, grad_lower_bound, grad_upper_bound


@triton.jit
def _evaluate_linear_flat_bottom_derivative_backward(
    raw_value, raw_lower_bound, raw_upper_bound, raw_upstream, active, DOUBLE: tl.constexpr
):
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    above = active & (raw_value > raw_upper_bound)
    below = active & (raw_value < raw_lower_bound) & (~above)
    upstream = raw_upstream.to(work)
    return tl.where(above, upstream, tl.where(below, -upstream, tl.full(upstream.shape, 0.0, work)))


@triton.jit(
    do_not_specialize=(
        "count",
        "TRAILING_SHAPE",
        "VALUE_STRIDES",
        "SLOPE_STRIDES",
        "LOWER_BOUND_STRIDES",
        "UPPER_BOUND_STRIDES",
    )
)
def _linear_flat_bottom_forward(
    value_ptr,
    slope_ptr,
    lower_bound_ptr,
    upper_bound_ptr,
    output_ptr,
    count,
    TRAILING_SHAPE,
    VALUE_STRIDES,
    SLOPE_STRIDES,
    LOWER_BOUND_STRIDES,
    UPPER_BOUND_STRIDES,
    RANK: tl.constexpr,
    VALUE_MODE: tl.constexpr,
    SLOPE_MODE: tl.constexpr,
    LOWER_BOUND_MODE: tl.constexpr,
    UPPER_BOUND_MODE: tl.constexpr,
    NEGATE_VALUE: tl.constexpr,
    NEGATE_SLOPE: tl.constexpr,
    NEGATE_LOWER_BOUND: tl.constexpr,
    NEGATE_UPPER_BOUND: tl.constexpr,
    IS_DERIVATIVE: tl.constexpr,
    DOUBLE: tl.constexpr,
    WIDE_INDEX: tl.constexpr,
    BLOCK_ELEMENTS: tl.constexpr,
):
    program = tl.program_id(0).to(tl.int64)
    step = tl.num_programs(0).to(tl.int64) * BLOCK_ELEMENTS
    source_dtype: tl.constexpr = output_ptr.dtype.element_ty
    index_type: tl.constexpr = tl.int64 if WIDE_INDEX else tl.int32
    lanes = tl.arange(0, BLOCK_ELEMENTS).to(index_type)
    zero_tile = tl.zeros([BLOCK_ELEMENTS], dtype=source_dtype)

    scalar_value = _load_broadcast_scalar(value_ptr, NEGATE_VALUE, BLOCK_ELEMENTS) if VALUE_MODE == 0 else zero_tile
    scalar_slope = _load_broadcast_scalar(slope_ptr, NEGATE_SLOPE, BLOCK_ELEMENTS) if SLOPE_MODE == 0 else zero_tile
    scalar_lower = (
        _load_broadcast_scalar(lower_bound_ptr, NEGATE_LOWER_BOUND, BLOCK_ELEMENTS)
        if LOWER_BOUND_MODE == 0
        else zero_tile
    )
    scalar_upper = (
        _load_broadcast_scalar(upper_bound_ptr, NEGATE_UPPER_BOUND, BLOCK_ELEMENTS)
        if UPPER_BOUND_MODE == 0
        else zero_tile
    )
    decode_any: tl.constexpr = VALUE_MODE == 2 or SLOPE_MODE == 2 or LOWER_BOUND_MODE == 2 or UPPER_BOUND_MODE == 2

    for start in range(program * BLOCK_ELEMENTS, count, step):
        index = tl.cast(start, index_type) + lanes
        index_int64 = index.to(tl.int64)
        active = index < count

        value_offset = tl.zeros([BLOCK_ELEMENTS], dtype=tl.int64)
        slope_offset = tl.zeros([BLOCK_ELEMENTS], dtype=tl.int64)
        lower_offset = tl.zeros([BLOCK_ELEMENTS], dtype=tl.int64)
        upper_offset = tl.zeros([BLOCK_ELEMENTS], dtype=tl.int64)

        if decode_any:
            remaining = index
            for axis in tl.static_range(RANK - 1, 0, -1):
                extent = TRAILING_SHAPE[axis - 1]
                coordinate = (remaining % extent).to(tl.int64)
                if VALUE_MODE == 2:
                    value_offset += coordinate * VALUE_STRIDES[axis]
                if SLOPE_MODE == 2:
                    slope_offset += coordinate * SLOPE_STRIDES[axis]
                if LOWER_BOUND_MODE == 2:
                    lower_offset += coordinate * LOWER_BOUND_STRIDES[axis]
                if UPPER_BOUND_MODE == 2:
                    upper_offset += coordinate * UPPER_BOUND_STRIDES[axis]
                remaining = remaining // extent
            remaining_int64 = remaining.to(tl.int64)
            if VALUE_MODE == 2:
                value_offset += remaining_int64 * VALUE_STRIDES[0]
            if SLOPE_MODE == 2:
                slope_offset += remaining_int64 * SLOPE_STRIDES[0]
            if LOWER_BOUND_MODE == 2:
                lower_offset += remaining_int64 * LOWER_BOUND_STRIDES[0]
            if UPPER_BOUND_MODE == 2:
                upper_offset += remaining_int64 * UPPER_BOUND_STRIDES[0]

        value = _load_tile_operand(value_ptr, scalar_value, index_int64, value_offset, active, VALUE_MODE, NEGATE_VALUE)
        slope = _load_tile_operand(slope_ptr, scalar_slope, index_int64, slope_offset, active, SLOPE_MODE, NEGATE_SLOPE)
        lower = _load_tile_operand(
            lower_bound_ptr, scalar_lower, index_int64, lower_offset, active, LOWER_BOUND_MODE, NEGATE_LOWER_BOUND
        )
        upper = _load_tile_operand(
            upper_bound_ptr, scalar_upper, index_int64, upper_offset, active, UPPER_BOUND_MODE, NEGATE_UPPER_BOUND
        )
        tl.store(
            output_ptr + index_int64,
            _evaluate_linear_flat_bottom_forward(value, slope, lower, upper, IS_DERIVATIVE, DOUBLE),
            active,
        )


@triton.jit(
    do_not_specialize=(
        "count",
        "last_extent",
        "TRAILING_SHAPE",
        "VALUE_STRIDES",
        "SLOPE_STRIDES",
        "LOWER_BOUND_STRIDES",
        "UPPER_BOUND_STRIDES",
        "UPSTREAM_STRIDES",
        "GRAD_VALUE_STRIDES",
        "GRAD_SLOPE_STRIDES",
        "GRAD_LOWER_BOUND_STRIDES",
        "GRAD_UPPER_BOUND_STRIDES",
    )
)
def _linear_flat_bottom_backward(
    value_ptr,
    slope_ptr,
    lower_bound_ptr,
    upper_bound_ptr,
    upstream_ptr,
    grad_value_ptr,
    grad_slope_ptr,
    grad_lower_bound_ptr,
    grad_upper_bound_ptr,
    count,
    last_extent,
    TRAILING_SHAPE,
    VALUE_STRIDES,
    SLOPE_STRIDES,
    LOWER_BOUND_STRIDES,
    UPPER_BOUND_STRIDES,
    UPSTREAM_STRIDES,
    GRAD_VALUE_STRIDES,
    GRAD_SLOPE_STRIDES,
    GRAD_LOWER_BOUND_STRIDES,
    GRAD_UPPER_BOUND_STRIDES,
    RANK: tl.constexpr,
    VALUE_MODE: tl.constexpr,
    SLOPE_MODE: tl.constexpr,
    LOWER_BOUND_MODE: tl.constexpr,
    UPPER_BOUND_MODE: tl.constexpr,
    UPSTREAM_MODE: tl.constexpr,
    REDUCE_VALUE: tl.constexpr,
    REDUCE_SLOPE: tl.constexpr,
    REDUCE_LOWER_BOUND: tl.constexpr,
    REDUCE_UPPER_BOUND: tl.constexpr,
    NEGATE_VALUE: tl.constexpr,
    NEGATE_SLOPE: tl.constexpr,
    NEGATE_LOWER_BOUND: tl.constexpr,
    NEGATE_UPPER_BOUND: tl.constexpr,
    NEGATE_UPSTREAM: tl.constexpr,
    IS_DERIVATIVE: tl.constexpr,
    DOUBLE: tl.constexpr,
    WIDE_INDEX: tl.constexpr,
    BLOCK_ELEMENTS: tl.constexpr,
):
    program = tl.program_id(0).to(tl.int64)
    step = tl.num_programs(0).to(tl.int64) * BLOCK_ELEMENTS
    source_dtype: tl.constexpr = value_ptr.dtype.element_ty
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    index_type: tl.constexpr = tl.int64 if WIDE_INDEX else tl.int32
    lanes = tl.arange(0, BLOCK_ELEMENTS).to(index_type)
    zero_tile = tl.zeros([BLOCK_ELEMENTS], dtype=source_dtype)

    scalar_value = _load_broadcast_scalar(value_ptr, NEGATE_VALUE, BLOCK_ELEMENTS) if VALUE_MODE == 0 else zero_tile
    scalar_slope = (
        _load_broadcast_scalar(slope_ptr, NEGATE_SLOPE, BLOCK_ELEMENTS)
        if (not IS_DERIVATIVE and SLOPE_MODE == 0)
        else zero_tile
    )
    scalar_lower = (
        _load_broadcast_scalar(lower_bound_ptr, NEGATE_LOWER_BOUND, BLOCK_ELEMENTS)
        if LOWER_BOUND_MODE == 0
        else zero_tile
    )
    scalar_upper = (
        _load_broadcast_scalar(upper_bound_ptr, NEGATE_UPPER_BOUND, BLOCK_ELEMENTS)
        if UPPER_BOUND_MODE == 0
        else zero_tile
    )
    scalar_upstream = (
        _load_broadcast_scalar(upstream_ptr, NEGATE_UPSTREAM, BLOCK_ELEMENTS) if UPSTREAM_MODE == 0 else zero_tile
    )

    acc_value = tl.full((), 0.0, work)
    acc_slope = tl.full((), 0.0, work)
    acc_lower = tl.full((), 0.0, work)
    acc_upper = tl.full((), 0.0, work)

    vec_value = tl.zeros([BLOCK_ELEMENTS], dtype=work)
    vec_slope = tl.zeros([BLOCK_ELEMENTS], dtype=work)
    vec_lower = tl.zeros([BLOCK_ELEMENTS], dtype=work)
    vec_upper = tl.zeros([BLOCK_ELEMENTS], dtype=work)

    decode_grad_value: tl.constexpr = (not IS_DERIVATIVE) and (REDUCE_VALUE == 3 or REDUCE_VALUE == 4)
    decode_grad_slope: tl.constexpr = REDUCE_SLOPE == 3 or REDUCE_SLOPE == 4
    decode_grad_lower: tl.constexpr = (not IS_DERIVATIVE) and (REDUCE_LOWER_BOUND == 3 or REDUCE_LOWER_BOUND == 4)
    decode_grad_upper: tl.constexpr = (not IS_DERIVATIVE) and (REDUCE_UPPER_BOUND == 3 or REDUCE_UPPER_BOUND == 4)
    decode_any: tl.constexpr = (
        VALUE_MODE == 2
        or ((not IS_DERIVATIVE) and SLOPE_MODE == 2)
        or LOWER_BOUND_MODE == 2
        or UPPER_BOUND_MODE == 2
        or UPSTREAM_MODE == 2
        or decode_grad_value
        or decode_grad_slope
        or decode_grad_lower
        or decode_grad_upper
    )

    for start in range(program * BLOCK_ELEMENTS, count, step):
        index = tl.cast(start, index_type) + lanes
        index_int64 = index.to(tl.int64)
        active = index < count

        value_offset = tl.zeros([BLOCK_ELEMENTS], dtype=tl.int64)
        slope_offset = tl.zeros([BLOCK_ELEMENTS], dtype=tl.int64)
        lower_offset = tl.zeros([BLOCK_ELEMENTS], dtype=tl.int64)
        upper_offset = tl.zeros([BLOCK_ELEMENTS], dtype=tl.int64)
        upstream_offset = tl.zeros([BLOCK_ELEMENTS], dtype=tl.int64)
        grad_value_offset = tl.zeros([BLOCK_ELEMENTS], dtype=tl.int64)
        grad_slope_offset = tl.zeros([BLOCK_ELEMENTS], dtype=tl.int64)
        grad_lower_offset = tl.zeros([BLOCK_ELEMENTS], dtype=tl.int64)
        grad_upper_offset = tl.zeros([BLOCK_ELEMENTS], dtype=tl.int64)

        if decode_any:
            remaining = index
            for axis in tl.static_range(RANK - 1, 0, -1):
                extent = TRAILING_SHAPE[axis - 1]
                coordinate = (remaining % extent).to(tl.int64)
                if VALUE_MODE == 2:
                    value_offset += coordinate * VALUE_STRIDES[axis]
                if not IS_DERIVATIVE and SLOPE_MODE == 2:
                    slope_offset += coordinate * SLOPE_STRIDES[axis]
                if LOWER_BOUND_MODE == 2:
                    lower_offset += coordinate * LOWER_BOUND_STRIDES[axis]
                if UPPER_BOUND_MODE == 2:
                    upper_offset += coordinate * UPPER_BOUND_STRIDES[axis]
                if UPSTREAM_MODE == 2:
                    upstream_offset += coordinate * UPSTREAM_STRIDES[axis]
                if decode_grad_value:
                    grad_value_offset += coordinate * GRAD_VALUE_STRIDES[axis]
                if decode_grad_slope:
                    grad_slope_offset += coordinate * GRAD_SLOPE_STRIDES[axis]
                if decode_grad_lower:
                    grad_lower_offset += coordinate * GRAD_LOWER_BOUND_STRIDES[axis]
                if decode_grad_upper:
                    grad_upper_offset += coordinate * GRAD_UPPER_BOUND_STRIDES[axis]
                remaining = remaining // extent
            remaining_int64 = remaining.to(tl.int64)
            if VALUE_MODE == 2:
                value_offset += remaining_int64 * VALUE_STRIDES[0]
            if not IS_DERIVATIVE and SLOPE_MODE == 2:
                slope_offset += remaining_int64 * SLOPE_STRIDES[0]
            if LOWER_BOUND_MODE == 2:
                lower_offset += remaining_int64 * LOWER_BOUND_STRIDES[0]
            if UPPER_BOUND_MODE == 2:
                upper_offset += remaining_int64 * UPPER_BOUND_STRIDES[0]
            if UPSTREAM_MODE == 2:
                upstream_offset += remaining_int64 * UPSTREAM_STRIDES[0]
            if decode_grad_value:
                grad_value_offset += remaining_int64 * GRAD_VALUE_STRIDES[0]
            if decode_grad_slope:
                grad_slope_offset += remaining_int64 * GRAD_SLOPE_STRIDES[0]
            if decode_grad_lower:
                grad_lower_offset += remaining_int64 * GRAD_LOWER_BOUND_STRIDES[0]
            if decode_grad_upper:
                grad_upper_offset += remaining_int64 * GRAD_UPPER_BOUND_STRIDES[0]

        value = _load_tile_operand(value_ptr, scalar_value, index_int64, value_offset, active, VALUE_MODE, NEGATE_VALUE)
        lower = _load_tile_operand(
            lower_bound_ptr, scalar_lower, index_int64, lower_offset, active, LOWER_BOUND_MODE, NEGATE_LOWER_BOUND
        )
        upper = _load_tile_operand(
            upper_bound_ptr, scalar_upper, index_int64, upper_offset, active, UPPER_BOUND_MODE, NEGATE_UPPER_BOUND
        )
        upstream = _load_tile_operand(
            upstream_ptr, scalar_upstream, index_int64, upstream_offset, active, UPSTREAM_MODE, NEGATE_UPSTREAM
        )

        if IS_DERIVATIVE:
            grad_slope = _evaluate_linear_flat_bottom_derivative_backward(value, lower, upper, upstream, active, DOUBLE)
        else:
            slope = _load_tile_operand(
                slope_ptr, scalar_slope, index_int64, slope_offset, active, SLOPE_MODE, NEGATE_SLOPE
            )
            grad_value, grad_slope, grad_lower, grad_upper = _evaluate_linear_flat_bottom_energy_backward(
                value,
                slope,
                lower,
                upper,
                upstream,
                active,
                REDUCE_VALUE != 0,
                REDUCE_SLOPE != 0,
                REDUCE_LOWER_BOUND != 0,
                REDUCE_UPPER_BOUND != 0,
                DOUBLE,
            )
            acc_value, vec_value = _accumulate_tile_grad(
                grad_value_ptr,
                index_int64,
                grad_value_offset,
                grad_value,
                acc_value,
                vec_value,
                active,
                REDUCE_VALUE,
                source_dtype,
                BLOCK_ELEMENTS,
            )
            acc_lower, vec_lower = _accumulate_tile_grad(
                grad_lower_bound_ptr,
                index_int64,
                grad_lower_offset,
                grad_lower,
                acc_lower,
                vec_lower,
                active,
                REDUCE_LOWER_BOUND,
                source_dtype,
                BLOCK_ELEMENTS,
            )
            acc_upper, vec_upper = _accumulate_tile_grad(
                grad_upper_bound_ptr,
                index_int64,
                grad_upper_offset,
                grad_upper,
                acc_upper,
                vec_upper,
                active,
                REDUCE_UPPER_BOUND,
                source_dtype,
                BLOCK_ELEMENTS,
            )

        acc_slope, vec_slope = _accumulate_tile_grad(
            grad_slope_ptr,
            index_int64,
            grad_slope_offset,
            grad_slope,
            acc_slope,
            vec_slope,
            active,
            REDUCE_SLOPE,
            source_dtype,
            BLOCK_ELEMENTS,
        )

    first_index = program * BLOCK_ELEMENTS + lanes.to(tl.int64)
    first_active = first_index < count
    col_offset = first_index % last_extent
    if not IS_DERIVATIVE:
        _flush_reduced_grad(grad_value_ptr, col_offset, first_active, acc_value, vec_value, REDUCE_VALUE)
        _flush_reduced_grad(grad_lower_bound_ptr, col_offset, first_active, acc_lower, vec_lower, REDUCE_LOWER_BOUND)
        _flush_reduced_grad(grad_upper_bound_ptr, col_offset, first_active, acc_upper, vec_upper, REDUCE_UPPER_BOUND)
    _flush_reduced_grad(grad_slope_ptr, col_offset, first_active, acc_slope, vec_slope, REDUCE_SLOPE)
