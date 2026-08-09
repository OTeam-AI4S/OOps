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

from oops.core.triton import centered_variance, divide_rn, negate_float_bits, row_offset, tile_loop_bound


@triton.jit
def _row_bases(
    rows,
    num_columns: tl.constexpr,
    strided_rows: tl.constexpr,
    inner_rows,
    inner_stride,
    outer_stride,
    row_shape=(),
    row_strides=(),
):
    rows = rows.to(tl.int64)
    if len(row_shape):
        return row_offset(rows, row_shape, row_strides)
    if strided_rows:
        return (rows // inner_rows) * outer_stride + (rows % inner_rows) * inner_stride
    return rows * num_columns


@triton.jit
def _read_tile(ptr, bases, columns, row_mask, num_columns: tl.constexpr, scalar=None, column_stride: tl.constexpr = 1):
    mask = row_mask[:, None] & (columns < num_columns)[None, :]
    dtype: tl.constexpr = tl.float64 if ptr.dtype.element_ty == tl.float64 else tl.float32
    if scalar is not None:
        return tl.where(mask, scalar, tl.full((), 0.0, dtype)), mask
    offsets = columns if column_stride == 1 else columns.to(tl.int64) * column_stride
    return tl.load(ptr + bases[:, None] + offsets[None, :], mask=mask, other=0.0).to(dtype), mask


@triton.jit
def _load_affine(ptr, columns, mask, other: tl.constexpr, layout: tl.constexpr):
    offset = columns if layout[0] == 1 else columns.to(tl.int64) * layout[0]
    value = tl.load(ptr + offset, mask=mask, other=-other if layout[1] else other)
    return negate_float_bits(value) if layout[1] else value


@triton.jit
def _grad_normalized(
    grad, weight_ptr, columns, num_columns: tl.constexpr, has_weight: tl.constexpr, weight_layout: tl.constexpr
):
    if has_weight:
        weight = _load_affine(weight_ptr, columns, columns < num_columns, 1.0, weight_layout).to(grad.dtype)
        return grad * weight[None, :]
    return grad


@triton.jit
def _row_origin(low, high):
    # The point nearest zero in the row range preserves small values in mixed-sign rows.
    return tl.minimum(tl.maximum(low, 0.0), high)


@triton.jit
def _tile_statistics(values, active, count):
    low = tl.min(tl.where(active[None, :], values, float("inf")), axis=1)
    high = tl.max(tl.where(active[None, :], values, -float("inf")), axis=1)
    origin = _row_origin(low, high)
    shifted = tl.where(active[None, :], values - origin[:, None], 0.0)
    mean = tl.sum(shifted, 1) / count
    centered = tl.where(active[None, :], shifted - mean[:, None], 0.0)
    return origin, mean, centered, centered_variance(centered, count)


@triton.jit
def _row_state(
    input_ptr,
    bases,
    row_mask,
    columns,
    hidden,
    mask,
    num_columns: tl.constexpr,
    eps,
    grad_output_ptr=None,
    grad_bases=None,
    grad=None,
    weight_ptr=None,
    has_weight: tl.constexpr = False,
    supplied_mean=None,
    supplied_rstd=None,
    grad_scalar=None,
    input_column_stride: tl.constexpr = 1,
    grad_column_stride: tl.constexpr = 1,
    weight_layout: tl.constexpr = (1, False),
):
    block_columns: tl.constexpr = columns.shape[0]
    count: tl.constexpr = min(block_columns, num_columns)
    compute_stats: tl.constexpr = supplied_mean is None
    need_gradient: tl.constexpr = grad is not None
    if compute_stats:
        origin, mean, centered, variance = _tile_statistics(hidden, columns < num_columns, count)
    else:
        # Native LayerNorm supplies an absolute mean.
        origin = tl.full(row_mask.shape, 0, hidden.dtype)
        mean = supplied_mean
        centered = tl.where(mask, hidden - mean[:, None], 0.0)
    grad_mean, grad_projection = tl.full(row_mask.shape, 0, hidden.dtype), tl.full(row_mask.shape, 0, hidden.dtype)
    if need_gradient:
        grad_sum = tl.sum(grad, axis=1)
        projection = tl.sum(grad * centered, axis=1)
    if compute_stats or need_gradient:
        for start in range(block_columns, tile_loop_bound(num_columns, block_columns), block_columns):
            tile_columns = tl.cast(start, tl.int64) + columns
            tile, tile_mask = _read_tile(
                input_ptr, bases, tile_columns, row_mask, num_columns, column_stride=input_column_stride
            )
            if compute_stats:
                tile_count = tl.minimum(block_columns, num_columns - start)
                local_origin, local_mean, tile_centered, local_variance = _tile_statistics(
                    tile, tile_columns < num_columns, tile_count
                )
                # Express both means relative to the origin of the merged row.
                merged = _row_origin(tl.minimum(origin, local_origin), tl.maximum(origin, local_origin))
                mean += origin - merged
                local_mean += local_origin - merged
                origin = merged
                share = tile_count.to(hidden.dtype) / (start + tile_count)
                delta = local_mean - mean
                next_mean = mean + share * delta
                variance = (1.0 - share) * (variance + share * delta * delta) + share * local_variance
            else:
                next_mean = mean
                tile_centered = tl.where(tile_mask, tile - mean[:, None], 0.0)
            if need_gradient:
                upstream, _ = _read_tile(
                    grad_output_ptr, grad_bases, tile_columns, row_mask, num_columns, grad_scalar, grad_column_stride
                )
                local_grad = _grad_normalized(
                    upstream, weight_ptr, tile_columns, num_columns, has_weight, weight_layout
                )
                local_sum = tl.sum(local_grad, axis=1)
                projection += tl.sum(local_grad * tile_centered, axis=1)
                if compute_stats:
                    # Recenter each weighted sum about the merged mean.
                    projection += grad_sum * (mean - next_mean) + local_sum * (local_mean - next_mean)
                grad_sum += local_sum
            mean = next_mean
    rstd = tl.rsqrt(variance + eps) if compute_stats else supplied_rstd
    if need_gradient:
        # Round the mean before subtraction to avoid amplifying a reciprocal error by rstd.
        grad_mean = divide_rn(grad_sum, num_columns)
        grad_projection = (projection / num_columns) * rstd
    return (origin, mean, rstd), grad_mean, grad_projection


@triton.jit
def _layer_norm_state(input_ptr, bases, rows, width: tl.constexpr, block: tl.constexpr, epsilon: tl.constexpr):
    r"""Compute a normalization state for contiguous feature rows."""
    columns = tl.arange(0, block)
    values, active = _read_tile(input_ptr, bases, columns, rows, width)
    state, _, _ = _row_state(input_ptr, bases, rows, columns, values, active, width, epsilon)
    return state


@triton.jit
def _layer_norm_value(values, state):
    origin, mean, rstd = state
    return ((values - origin[:, None]) - mean[:, None]) * rstd[:, None]


@triton.jit
def _layer_norm_apply_rstd(values, state):
    _, _, rstd = state
    return values * rstd[:, None]


@triton.jit
def _store_layer_norm_state(ptr, rows, stride, live, state):
    origin, mean, rstd = state
    tl.store(ptr + rows, mean, live)
    tl.store(ptr + stride + rows, rstd, live)
    tl.store(ptr + stride + stride + rows, origin, live)


@triton.jit
def _load_layer_norm_state(ptr, rows, stride, live):
    mean = tl.load(ptr + rows, live, 0.0)
    rstd = tl.load(ptr + stride + rows, live, 0.0)
    origin = tl.load(ptr + stride + stride + rows, live, 0.0)
    return origin, mean, rstd


@triton.jit
def _store_forward_tile(
    output_ptr,
    weight_ptr,
    bias_ptr,
    rows,
    columns,
    mask,
    normalized,
    num_columns: tl.constexpr,
    has_weight: tl.constexpr,
    has_bias: tl.constexpr,
    weight_layout: tl.constexpr,
    bias_layout: tl.constexpr,
):
    column_mask = columns < num_columns
    if has_weight:
        weight = _load_affine(weight_ptr, columns, column_mask, 1.0, weight_layout).to(normalized.dtype)
        normalized *= weight[None, :]
    if has_bias:
        bias = _load_affine(bias_ptr, columns, column_mask, 0.0, bias_layout).to(normalized.dtype)
        normalized += bias[None, :]
    tl.store(output_ptr + rows[:, None] * num_columns + columns[None, :], normalized, mask=mask)


@triton.jit
def _layer_norm_forward(
    input_ptr,
    weight_ptr,
    bias_ptr,
    output_ptr,
    num_rows,
    num_columns: tl.constexpr,
    strided_rows: tl.constexpr,
    inner_rows,
    inner_stride,
    outer_stride,
    row_shape,
    row_strides,
    eps: tl.constexpr,
    has_weight: tl.constexpr,
    has_bias: tl.constexpr,
    block_rows: tl.constexpr,
    block_columns: tl.constexpr,
    input_column_stride: tl.constexpr = 1,
    weight_layout: tl.constexpr = (1, False),
    bias_layout: tl.constexpr = (1, False),
    program_start=None,
) -> None:
    block = tl.program_id(0).to(tl.int64)
    if program_start is not None:
        block += tl.cast(program_start, tl.int64)
    rows = block * block_rows + tl.arange(0, block_rows)
    columns = tl.arange(0, block_columns)
    row_mask = rows < num_rows
    bases = _row_bases(rows, num_columns, strided_rows, inner_rows, inner_stride, outer_stride, row_shape, row_strides)
    hidden, mask = _read_tile(input_ptr, bases, columns, row_mask, num_columns, column_stride=input_column_stride)
    state, _, _ = _row_state(
        input_ptr, bases, row_mask, columns, hidden, mask, num_columns, eps, input_column_stride=input_column_stride
    )
    _store_forward_tile(
        output_ptr,
        weight_ptr,
        bias_ptr,
        rows,
        columns,
        mask,
        _layer_norm_value(hidden, state),
        num_columns,
        has_weight,
        has_bias,
        weight_layout,
        bias_layout,
    )
    for start in range(block_columns, tile_loop_bound(num_columns, block_columns), block_columns):
        tile_columns = tl.cast(start, tl.int64) + columns
        tile, tile_mask = _read_tile(
            input_ptr, bases, tile_columns, row_mask, num_columns, column_stride=input_column_stride
        )
        _store_forward_tile(
            output_ptr,
            weight_ptr,
            bias_ptr,
            rows,
            tile_columns,
            tile_mask,
            _layer_norm_value(tile, state),
            num_columns,
            has_weight,
            has_bias,
            weight_layout,
            bias_layout,
        )


@triton.jit
def _input_gradient(grad, normalized, rstd, grad_mean, grad_projection):
    return (grad - grad_mean[:, None] - normalized * grad_projection[:, None]) * rstd[:, None]


@triton.jit
def _store_affine_tile(
    partial_ptr,
    block,
    columns,
    weight_partial,
    bias_partial,
    num_columns: tl.constexpr,
    need_weight: tl.constexpr,
    need_bias: tl.constexpr,
):
    mask = columns < num_columns
    partial_ptr += block * num_columns + columns
    if need_weight:
        update = tl.sum(weight_partial, axis=0)
        tl.store(partial_ptr, update, mask=mask)
    if need_bias:
        partial_ptr += need_weight * tl.num_programs(0).to(tl.int64) * num_columns
        update = tl.sum(bias_partial, axis=0)
        tl.store(partial_ptr, update, mask=mask)


@triton.jit
def _layer_norm_backward(
    grad_output_ptr,
    input_ptr,
    weight_ptr,
    mean_ptr,
    rstd_ptr,
    grad_input_ptr,
    grad_affine_partial_ptr,
    block_start,
    num_rows,
    num_columns: tl.constexpr,
    strided_rows: tl.constexpr,
    inner_rows,
    inner_stride,
    outer_stride,
    row_shape,
    row_strides,
    strided_grad_rows: tl.constexpr,
    grad_inner_rows,
    grad_inner_stride,
    grad_outer_stride,
    grad_row_shape,
    grad_row_strides,
    has_weight: tl.constexpr,
    has_stats: tl.constexpr,
    need_grad_input: tl.constexpr,
    need_grad_weight: tl.constexpr,
    need_grad_bias: tl.constexpr,
    eps: tl.constexpr,
    block_rows: tl.constexpr,
    block_columns: tl.constexpr,
    rows_per_tile: tl.constexpr,
    grad_is_scalar: tl.constexpr = False,
    input_column_stride: tl.constexpr = 1,
    grad_column_stride: tl.constexpr = 1,
    weight_layout: tl.constexpr = (1, False),
) -> None:
    block = tl.program_id(0).to(tl.int64)
    local_rows = tl.arange(0, rows_per_tile)
    columns = tl.arange(0, block_columns)
    dtype: tl.constexpr = tl.float64 if grad_output_ptr.dtype.element_ty == tl.float64 else tl.float32
    grad_scalar = tl.load(grad_output_ptr).to(dtype) if grad_is_scalar else None
    weight_partial = tl.zeros((rows_per_tile, block_columns), dtype) if need_grad_weight else None
    bias_partial = tl.zeros((rows_per_tile, block_columns), dtype) if need_grad_bias else None

    for row_start in range(0, block_rows, rows_per_tile):
        rows = (block_start + block) * block_rows + row_start + local_rows
        row_mask = rows < num_rows
        dx_bases = rows * num_columns
        grad_bases = dx_bases
        if strided_grad_rows:
            grad_bases = _row_bases(
                rows,
                num_columns,
                True,
                grad_inner_rows,
                grad_inner_stride,
                grad_outer_stride,
                grad_row_shape,
                grad_row_strides,
            )
        grad_output, mask = _read_tile(
            grad_output_ptr, grad_bases, columns, row_mask, num_columns, grad_scalar, grad_column_stride
        )
        if need_grad_input or need_grad_weight:
            bases = _row_bases(
                rows, num_columns, strided_rows, inner_rows, inner_stride, outer_stride, row_shape, row_strides
            )
            hidden, _ = _read_tile(input_ptr, bases, columns, row_mask, num_columns, column_stride=input_column_stride)
            supplied_mean = tl.load(mean_ptr + rows, mask=row_mask, other=0.0).to(dtype) if has_stats else None
            supplied_rstd = tl.load(rstd_ptr + rows, mask=row_mask, other=0.0).to(dtype) if has_stats else None
            grad = (
                _grad_normalized(grad_output, weight_ptr, columns, num_columns, has_weight, weight_layout)
                if need_grad_input
                else None
            )
            state, grad_mean, grad_projection = _row_state(
                input_ptr,
                bases,
                row_mask,
                columns,
                hidden,
                mask,
                num_columns,
                eps,
                grad_output_ptr,
                grad_bases,
                grad,
                weight_ptr,
                has_weight,
                supplied_mean,
                supplied_rstd,
                grad_scalar,
                input_column_stride,
                grad_column_stride,
                weight_layout,
            )
            rstd = state[2]
            normalized = tl.where(mask, _layer_norm_value(hidden, state), 0.0)
        if need_grad_input:
            grad_input = _input_gradient(grad, normalized, rstd, grad_mean, grad_projection)
            tl.store(grad_input_ptr + dx_bases[:, None] + columns[None, :], grad_input, mask=mask)
        if need_grad_weight:
            weight_partial += grad_output * normalized
        if need_grad_bias:
            bias_partial += grad_output

        for start in range(block_columns, tile_loop_bound(num_columns, block_columns), block_columns):
            tile_columns = tl.cast(start, tl.int64) + columns
            upstream, tile_mask = _read_tile(
                grad_output_ptr, grad_bases, tile_columns, row_mask, num_columns, grad_scalar, grad_column_stride
            )
            if need_grad_input or need_grad_weight:
                tile, _ = _read_tile(
                    input_ptr, bases, tile_columns, row_mask, num_columns, column_stride=input_column_stride
                )
                tile_normalized = tl.where(tile_mask, _layer_norm_value(tile, state), 0.0)
            if need_grad_input:
                tile_grad = _grad_normalized(upstream, weight_ptr, tile_columns, num_columns, has_weight, weight_layout)
                tile_dx = _input_gradient(tile_grad, tile_normalized, rstd, grad_mean, grad_projection)
                tl.store(grad_input_ptr + dx_bases[:, None] + tile_columns[None, :], tile_dx, mask=tile_mask)
            if need_grad_weight or need_grad_bias:
                _store_affine_tile(
                    grad_affine_partial_ptr,
                    block,
                    tile_columns,
                    upstream * tile_normalized if need_grad_weight else None,
                    upstream,
                    num_columns,
                    need_grad_weight,
                    need_grad_bias,
                )

    _store_affine_tile(
        grad_affine_partial_ptr,
        block,
        columns,
        weight_partial,
        bias_partial,
        num_columns,
        need_grad_weight,
        need_grad_bias,
    )


@triton.jit
def _layer_norm_affine_backward_reduce(
    affine_partials_ptr,
    grad_weight_ptr,
    grad_bias_ptr,
    previous_weight_ptr,
    previous_bias_ptr,
    num_blocks,
    num_columns: tl.constexpr,
    need_weight: tl.constexpr,
    need_bias: tl.constexpr,
    has_previous: tl.constexpr,
    block_rows: tl.constexpr,
    block_columns: tl.constexpr,
    rows_per_program: tl.constexpr,
):
    columns = tl.program_id(0).to(tl.int64) * block_columns + tl.arange(0, block_columns)
    partition = tl.program_id(1).to(tl.int64)
    rows = tl.arange(0, block_rows)
    if need_weight:
        weight_accumulator = tl.zeros((block_rows, block_columns), affine_partials_ptr.dtype.element_ty)
    if need_bias:
        bias_accumulator = tl.zeros((block_rows, block_columns), affine_partials_ptr.dtype.element_ty)
    for begin in range(partition * rows_per_program, (partition + 1) * rows_per_program, block_rows):
        partial_rows = begin + rows
        offsets = partial_rows[:, None] * num_columns + columns[None, :]
        mask = (partial_rows < num_blocks)[:, None] & (columns < num_columns)[None, :]
        if need_weight:
            weight_accumulator += tl.load(affine_partials_ptr + offsets, mask=mask, other=0)
        if need_bias:
            bias_accumulator += tl.load(
                affine_partials_ptr + offsets + need_weight * tl.cast(num_blocks, tl.int64) * num_columns,
                mask=mask,
                other=0,
            )
    if need_weight:
        weight_sum = tl.sum(weight_accumulator, 0)
        if has_previous:
            weight_sum += tl.load(previous_weight_ptr + columns, columns < num_columns, 0)
        tl.store(
            grad_weight_ptr + partition * num_columns + columns,
            weight_sum,
            mask=columns < num_columns,
        )
    if need_bias:
        bias_sum = tl.sum(bias_accumulator, 0)
        if has_previous:
            bias_sum += tl.load(previous_bias_ptr + columns, columns < num_columns, 0)
        tl.store(
            grad_bias_ptr + partition * num_columns + columns,
            bias_sum,
            mask=columns < num_columns,
        )
