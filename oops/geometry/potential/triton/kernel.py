# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import triton
import triton.language as tl

from oops.core.triton import negate_float_bits


@triton.jit
def _decode_row_offset(row, TAIL_SHAPE, STRIDES, RANK: tl.constexpr):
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
def _load_shared_operand(ptr, columns, width, MODE: tl.constexpr, NEGATE: tl.constexpr, BLOCK_ROWS: tl.constexpr):
    # Scalars and per-column parameters are invariant across this program's rows.
    if MODE == 0:
        shared = tl.load(ptr)
    elif MODE == 3:
        shared = tl.load(ptr + columns, columns < width, 0.0)[None, :]
    else:
        shared = tl.full((), 0.0, ptr.dtype.element_ty)
    if NEGATE:
        shared = negate_float_bits(shared)
    return tl.broadcast_to(shared, [BLOCK_ROWS, columns.shape[0]])


@triton.jit
def _tile_offset(rows, columns, TAIL_SHAPE, STRIDES, RANK: tl.constexpr):
    if RANK == 1:
        return columns[None, :].to(tl.int64) * STRIDES[0]
    else:
        row_base = _decode_row_offset(rows.to(tl.int64), TAIL_SHAPE, STRIDES, RANK - 1)
        return row_base[:, None] + columns[None, :].to(tl.int64) * STRIDES[RANK - 1]


@triton.jit
def _load_tile_operand(
    ptr,
    shared,
    index,
    rows,
    columns,
    height,
    active,
    TAIL_SHAPE,
    STRIDES,
    RANK: tl.constexpr,
    MODE: tl.constexpr,
    NEGATE: tl.constexpr,
):
    if MODE == 0 or MODE == 3:
        return shared
    elif MODE == 4:
        row_base = _decode_row_offset(rows.to(tl.int64), TAIL_SHAPE, STRIDES, RANK - 1)
        row_value = tl.load(ptr + row_base, rows < height, 0.0)
        if NEGATE:
            row_value = negate_float_bits(row_value)
        return tl.broadcast_to(row_value[:, None], [rows.shape[0], columns.shape[0]])
    else:
        offset = _tile_offset(rows, columns, TAIL_SHAPE, STRIDES, RANK) if MODE == 2 else index
        loaded = tl.load(ptr + offset, active, 0.0)
        if NEGATE:
            loaded = negate_float_bits(loaded)
        return loaded


@triton.jit
def _accumulate_tile_grad(
    grad_ptr,
    index,
    rows,
    columns,
    grad,
    scalar_acc,
    vec_acc,
    active,
    height,
    TAIL_SHAPE,
    STRIDES,
    RANK: tl.constexpr,
    REDUCE: tl.constexpr,
):
    # 0 = disabled, 1 = direct, 2 = scalar, 3 = general broadcast, 4 = row,
    # 5 = column with several row shards, 6 = column with a single owner.
    if REDUCE == 1:
        tl.store(grad_ptr + index, grad, active)
    elif REDUCE == 2:
        scalar_acc += tl.sum(grad)
    elif REDUCE == 3:
        offset = _tile_offset(rows, columns, TAIL_SHAPE, STRIDES, RANK)
        tl.atomic_add(grad_ptr + offset, grad, mask=active, sem="relaxed")
    elif REDUCE == 4:
        offset = _decode_row_offset(rows.to(tl.int64), TAIL_SHAPE, STRIDES, RANK - 1)
        tl.atomic_add(grad_ptr + offset, tl.sum(grad, axis=1), mask=rows < height, sem="relaxed")
    elif REDUCE == 5 or REDUCE == 6:
        vec_acc += grad
    return scalar_acc, vec_acc


@triton.jit
def _flush_column_grad(grad_ptr, columns, width, vec_acc, REDUCE: tl.constexpr):
    if REDUCE == 5:
        tl.atomic_add(grad_ptr + columns, tl.sum(vec_acc, axis=0), mask=columns < width, sem="relaxed")
    elif REDUCE == 6:
        tl.store(grad_ptr + columns, tl.sum(vec_acc, axis=0), columns < width)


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
    difference = tl.where(above, value - upper_bound, lower_bound - value).to(source_dtype).to(work)
    return tl.where(above | below, (slope * difference).to(source_dtype), zero)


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
        difference = tl.where(above, value - upper_bound, lower_bound - value).to(source_dtype).to(work)
        grad_slope = tl.where(above | below, (upstream * difference).to(source_dtype).to(work), zero)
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
        "height",
        "width",
        "column_programs",
        "row_programs",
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
    height,
    width,
    column_programs,
    row_programs,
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
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
):
    program = tl.program_id(0)
    index_type: tl.constexpr = tl.int64 if WIDE_INDEX else tl.int32
    column_start = (program % column_programs if RANK > 1 else program).to(tl.int64) * BLOCK_COLUMNS
    row_start = (program // column_programs).to(tl.int64) * BLOCK_ROWS if RANK > 1 else 0
    row_step = row_programs * BLOCK_ROWS if RANK > 1 else 1

    for first_column in range(column_start, width, column_programs * BLOCK_COLUMNS):
        columns = tl.cast(first_column, index_type) + tl.arange(0, BLOCK_COLUMNS)
        shared_value = _load_shared_operand(value_ptr, columns, width, VALUE_MODE, NEGATE_VALUE, BLOCK_ROWS)
        shared_slope = _load_shared_operand(slope_ptr, columns, width, SLOPE_MODE, NEGATE_SLOPE, BLOCK_ROWS)
        shared_lower = _load_shared_operand(
            lower_bound_ptr, columns, width, LOWER_BOUND_MODE, NEGATE_LOWER_BOUND, BLOCK_ROWS
        )
        shared_upper = _load_shared_operand(
            upper_bound_ptr, columns, width, UPPER_BOUND_MODE, NEGATE_UPPER_BOUND, BLOCK_ROWS
        )

        for first_row in range(row_start, height if RANK > 1 else 1, row_step):
            rows = tl.cast(first_row, index_type) + tl.arange(0, BLOCK_ROWS)
            index = rows[:, None] * width + columns[None, :]
            active = (rows[:, None] < height) & (columns[None, :] < width)
            value = _load_tile_operand(
                value_ptr,
                shared_value,
                index,
                rows,
                columns,
                height,
                active,
                TRAILING_SHAPE,
                VALUE_STRIDES,
                RANK,
                VALUE_MODE,
                NEGATE_VALUE,
            )
            slope = _load_tile_operand(
                slope_ptr,
                shared_slope,
                index,
                rows,
                columns,
                height,
                active,
                TRAILING_SHAPE,
                SLOPE_STRIDES,
                RANK,
                SLOPE_MODE,
                NEGATE_SLOPE,
            )
            lower = _load_tile_operand(
                lower_bound_ptr,
                shared_lower,
                index,
                rows,
                columns,
                height,
                active,
                TRAILING_SHAPE,
                LOWER_BOUND_STRIDES,
                RANK,
                LOWER_BOUND_MODE,
                NEGATE_LOWER_BOUND,
            )
            upper = _load_tile_operand(
                upper_bound_ptr,
                shared_upper,
                index,
                rows,
                columns,
                height,
                active,
                TRAILING_SHAPE,
                UPPER_BOUND_STRIDES,
                RANK,
                UPPER_BOUND_MODE,
                NEGATE_UPPER_BOUND,
            )
            tl.store(
                output_ptr + index,
                _evaluate_linear_flat_bottom_forward(value, slope, lower, upper, IS_DERIVATIVE, DOUBLE),
                active,
            )


@triton.jit(
    do_not_specialize=(
        "height",
        "width",
        "column_programs",
        "row_programs",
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
    height,
    width,
    column_programs,
    row_programs,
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
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
):
    program = tl.program_id(0)
    index_type: tl.constexpr = tl.int64 if WIDE_INDEX else tl.int32
    column_start = (program % column_programs if RANK > 1 else program).to(tl.int64) * BLOCK_COLUMNS
    row_start = (program // column_programs).to(tl.int64) * BLOCK_ROWS if RANK > 1 else 0
    row_step = row_programs * BLOCK_ROWS if RANK > 1 else 1
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32

    acc_value = tl.full((), 0.0, work)
    acc_slope = tl.full((), 0.0, work)
    acc_lower = tl.full((), 0.0, work)
    acc_upper = tl.full((), 0.0, work)

    for first_column in range(column_start, width, column_programs * BLOCK_COLUMNS):
        columns = tl.cast(first_column, index_type) + tl.arange(0, BLOCK_COLUMNS)
        shared_value = _load_shared_operand(value_ptr, columns, width, VALUE_MODE, NEGATE_VALUE, BLOCK_ROWS)
        shared_slope = _load_shared_operand(slope_ptr, columns, width, SLOPE_MODE, NEGATE_SLOPE, BLOCK_ROWS)
        shared_lower = _load_shared_operand(
            lower_bound_ptr, columns, width, LOWER_BOUND_MODE, NEGATE_LOWER_BOUND, BLOCK_ROWS
        )
        shared_upper = _load_shared_operand(
            upper_bound_ptr, columns, width, UPPER_BOUND_MODE, NEGATE_UPPER_BOUND, BLOCK_ROWS
        )
        shared_upstream = _load_shared_operand(upstream_ptr, columns, width, UPSTREAM_MODE, NEGATE_UPSTREAM, BLOCK_ROWS)
        vec_value = tl.zeros([BLOCK_ROWS, BLOCK_COLUMNS], dtype=work)
        vec_slope = tl.zeros([BLOCK_ROWS, BLOCK_COLUMNS], dtype=work)
        vec_lower = tl.zeros([BLOCK_ROWS, BLOCK_COLUMNS], dtype=work)
        vec_upper = tl.zeros([BLOCK_ROWS, BLOCK_COLUMNS], dtype=work)

        for first_row in range(row_start, height if RANK > 1 else 1, row_step):
            rows = tl.cast(first_row, index_type) + tl.arange(0, BLOCK_ROWS)
            index = rows[:, None] * width + columns[None, :]
            active = (rows[:, None] < height) & (columns[None, :] < width)
            value = _load_tile_operand(
                value_ptr,
                shared_value,
                index,
                rows,
                columns,
                height,
                active,
                TRAILING_SHAPE,
                VALUE_STRIDES,
                RANK,
                VALUE_MODE,
                NEGATE_VALUE,
            )
            slope = _load_tile_operand(
                slope_ptr,
                shared_slope,
                index,
                rows,
                columns,
                height,
                active,
                TRAILING_SHAPE,
                SLOPE_STRIDES,
                RANK,
                SLOPE_MODE,
                NEGATE_SLOPE,
            )
            lower = _load_tile_operand(
                lower_bound_ptr,
                shared_lower,
                index,
                rows,
                columns,
                height,
                active,
                TRAILING_SHAPE,
                LOWER_BOUND_STRIDES,
                RANK,
                LOWER_BOUND_MODE,
                NEGATE_LOWER_BOUND,
            )
            upper = _load_tile_operand(
                upper_bound_ptr,
                shared_upper,
                index,
                rows,
                columns,
                height,
                active,
                TRAILING_SHAPE,
                UPPER_BOUND_STRIDES,
                RANK,
                UPPER_BOUND_MODE,
                NEGATE_UPPER_BOUND,
            )
            upstream = _load_tile_operand(
                upstream_ptr,
                shared_upstream,
                index,
                rows,
                columns,
                height,
                active,
                TRAILING_SHAPE,
                UPSTREAM_STRIDES,
                RANK,
                UPSTREAM_MODE,
                NEGATE_UPSTREAM,
            )

            if IS_DERIVATIVE:
                grad_slope = _evaluate_linear_flat_bottom_derivative_backward(
                    value, lower, upper, upstream, active, DOUBLE
                )
            else:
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
                    index,
                    rows,
                    columns,
                    grad_value,
                    acc_value,
                    vec_value,
                    active,
                    height,
                    TRAILING_SHAPE,
                    GRAD_VALUE_STRIDES,
                    RANK,
                    REDUCE_VALUE,
                )
                acc_lower, vec_lower = _accumulate_tile_grad(
                    grad_lower_bound_ptr,
                    index,
                    rows,
                    columns,
                    grad_lower,
                    acc_lower,
                    vec_lower,
                    active,
                    height,
                    TRAILING_SHAPE,
                    GRAD_LOWER_BOUND_STRIDES,
                    RANK,
                    REDUCE_LOWER_BOUND,
                )
                acc_upper, vec_upper = _accumulate_tile_grad(
                    grad_upper_bound_ptr,
                    index,
                    rows,
                    columns,
                    grad_upper,
                    acc_upper,
                    vec_upper,
                    active,
                    height,
                    TRAILING_SHAPE,
                    GRAD_UPPER_BOUND_STRIDES,
                    RANK,
                    REDUCE_UPPER_BOUND,
                )
            acc_slope, vec_slope = _accumulate_tile_grad(
                grad_slope_ptr,
                index,
                rows,
                columns,
                grad_slope,
                acc_slope,
                vec_slope,
                active,
                height,
                TRAILING_SHAPE,
                GRAD_SLOPE_STRIDES,
                RANK,
                REDUCE_SLOPE,
            )

        _flush_column_grad(grad_value_ptr, columns, width, vec_value, REDUCE_VALUE)
        _flush_column_grad(grad_slope_ptr, columns, width, vec_slope, REDUCE_SLOPE)
        _flush_column_grad(grad_lower_bound_ptr, columns, width, vec_lower, REDUCE_LOWER_BOUND)
        _flush_column_grad(grad_upper_bound_ptr, columns, width, vec_upper, REDUCE_UPPER_BOUND)

    if REDUCE_VALUE == 2:
        tl.atomic_add(grad_value_ptr, acc_value, sem="relaxed")
    if REDUCE_SLOPE == 2:
        tl.atomic_add(grad_slope_ptr, acc_slope, sem="relaxed")
    if REDUCE_LOWER_BOUND == 2:
        tl.atomic_add(grad_lower_bound_ptr, acc_lower, sem="relaxed")
    if REDUCE_UPPER_BOUND == 2:
        tl.atomic_add(grad_upper_bound_ptr, acc_upper, sem="relaxed")
