# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import triton
import triton.language as tl

from oops.core.triton import feature_tile_id, negate_float_bits, paged_program_id, round_tf32, tile_loop_bound
from oops.normalization.layer_norm.triton.backend import (
    layer_norm_state,
    layer_norm_value,
    load_layer_norm_state,
    store_layer_norm_state,
)


@triton.jit
def _projection_dot(left, right, precision: tl.constexpr, accumulator=None):
    if precision == "tf32":
        left, right = round_tf32(left), round_tf32(right)
    return tl.dot(left, right, accumulator, input_precision=precision)


@triton.jit
def _pair_tile(pair_ptr, rows, row_mask, columns, column_mask, channels):
    return tl.load(
        pair_ptr + rows[:, None].to(tl.int64) * channels + columns[None, :],
        mask=row_mask[:, None] & column_mask[None, :],
        other=0.0,
    ).to(tl.float32)


@triton.jit
def _tile_ln_state(tile, pair_ptr, rows, row_mask, column_mask, channels: tl.constexpr, eps: tl.constexpr):
    active = row_mask[:, None] & column_mask[None, :]
    anchor = tl.load(pair_ptr + rows.to(tl.int64) * channels, mask=row_mask & (channels > 0), other=0.0).to(tl.float32)
    shifted = tl.where(active, tile - anchor[:, None], 0.0)
    centered_mean = tl.sum(shifted, axis=1) / channels
    centered = tl.where(active, shifted - centered_mean[:, None], 0.0)
    rstd = tl.rsqrt(tl.sum(centered * centered, axis=1) / channels + eps)
    return centered, rstd, (anchor, centered_mean, rstd)


@triton.jit
def _normalized_tile(
    normalized,
    norm_weight,
    norm_bias,
    columns,
    column_mask,
    dtype: tl.constexpr,
    has_norm_bias: tl.constexpr,
):
    weight = tl.load(norm_weight + columns, mask=column_mask, other=0.0).to(tl.float32)
    if has_norm_bias:
        bias = tl.load(norm_bias + columns, mask=column_mask, other=0.0).to(tl.float32)
    else:
        bias = tl.zeros(columns.shape, tl.float32)
    return (weight[None, :] * normalized + bias[None, :]).to(dtype)


@triton.jit
def _projected_offsets(
    rows, heads, rows_per_batch, num_heads, output_layout: tl.constexpr, single_batch: tl.constexpr = False
):
    if output_layout == "head_major":
        if single_batch:
            return heads[:, None].to(tl.int64) * rows_per_batch + rows[None, :]
        batch = rows // rows_per_batch
        pair_row = rows - batch * rows_per_batch
        return (batch[None, :] * num_heads + heads[:, None]) * rows_per_batch + pair_row[None, :]
    else:
        return rows[:, None] * num_heads + heads[None, :]


@triton.jit
def _projected_gradient(
    upstream_ptr,
    rows,
    row_mask,
    heads,
    head_mask,
    rows_per_batch,
    num_heads,
    output_layout: tl.constexpr,
    upstream_head_stride,
    upstream_negative: tl.constexpr,
    single_batch: tl.constexpr = False,
):
    if upstream_head_stride is not None:
        values = tl.load(upstream_ptr + heads.to(tl.int64) * upstream_head_stride, head_mask, other=0.0)
        if upstream_negative:
            values = negate_float_bits(values)
        active = row_mask[:, None] & head_mask[None, :]
        return tl.where(active, values[None, :], tl.full((), 0.0, values.dtype))
    offsets = _projected_offsets(rows, heads, rows_per_batch, num_heads, output_layout, single_batch)
    if output_layout == "head_major":
        return tl.trans(tl.load(upstream_ptr + offsets, head_mask[:, None] & row_mask[None, :], other=0.0))
    else:
        return tl.load(upstream_ptr + offsets, row_mask[:, None] & head_mask[None, :], other=0.0)


@triton.jit
def _load_projection(projection, heads, head_mask, columns, column_mask, channels):
    return tl.load(
        projection + heads[:, None].to(tl.int64) * channels + columns[None, :],
        mask=head_mask[:, None] & column_mask[None, :],
        other=0.0,
    )


@triton.jit
def _norm_projection_forward(
    pair_ptr,
    norm_weight_ptr,
    norm_bias_ptr,
    projection_weight_ptr,
    output_ptr,
    M,
    rows_per_batch,
    K: tl.constexpr,
    H: tl.constexpr,
    eps: tl.constexpr,
    has_norm_bias: tl.constexpr,
    output_layout: tl.constexpr,
    block_m: tl.constexpr,
    block_k: tl.constexpr,
    block_h: tl.constexpr,
    input_precision: tl.constexpr,
    program_start=None,
) -> None:
    rows = paged_program_id(program_start) * block_m + tl.arange(0, block_m)
    first_head = feature_tile_id() * block_h
    if first_head >= H:
        return
    heads = first_head + tl.arange(0, block_h)
    row_mask, head_mask = rows < M, heads < H
    projection_block: tl.constexpr = (
        min(block_k, 32)
        if (
            input_precision == "tf32x3"
            or input_precision == "bf16x9"
            or input_precision == "bf16x6"
            or input_precision == "bf16x3"
        )
        else block_k
    )
    if K <= block_k:
        columns = tl.arange(0, block_k)
        column_mask = columns < K
        pair = _pair_tile(pair_ptr, rows, row_mask, columns, column_mask, K)
        centered, rstd, state = _tile_ln_state(pair, pair_ptr, rows, row_mask, column_mask, K, eps)
        if K <= projection_block:
            normal = _normalized_tile(
                centered * rstd[:, None],
                norm_weight_ptr,
                norm_bias_ptr,
                columns,
                column_mask,
                projection_weight_ptr.dtype.element_ty,
                has_norm_bias,
            )
            weight = _load_projection(projection_weight_ptr, heads, head_mask, columns, column_mask, K)
            projected = _projection_dot(normal, tl.trans(weight), input_precision)
        else:
            lanes = tl.arange(0, projection_block)
            projected = tl.zeros((block_m, block_h), tl.float32)
            for start in range(0, tile_loop_bound(K, projection_block), projection_block):
                cols = start + lanes
                col_mask = cols < K
                tile = _pair_tile(pair_ptr, rows, row_mask, cols, col_mask, K)
                normal = _normalized_tile(
                    layer_norm_value(tile, state),
                    norm_weight_ptr,
                    norm_bias_ptr,
                    cols,
                    col_mask,
                    projection_weight_ptr.dtype.element_ty,
                    has_norm_bias,
                )
                weight = _load_projection(projection_weight_ptr, heads, head_mask, cols, col_mask, K)
                projected = _projection_dot(normal, tl.trans(weight), input_precision, projected)
    else:
        state = layer_norm_state(pair_ptr, rows * K, row_mask, K, block_k, eps)
        lanes = tl.arange(0, projection_block)
        projected = tl.zeros((block_m, block_h), tl.float32)
        for start in range(0, tile_loop_bound(K, projection_block), projection_block):
            columns = start + lanes
            column_mask = columns < K
            pair = _pair_tile(pair_ptr, rows, row_mask, columns, column_mask, K)
            normal = _normalized_tile(
                layer_norm_value(pair, state),
                norm_weight_ptr,
                norm_bias_ptr,
                columns,
                column_mask,
                projection_weight_ptr.dtype.element_ty,
                has_norm_bias,
            )
            weight = _load_projection(projection_weight_ptr, heads, head_mask, columns, column_mask, K)
            projected = _projection_dot(normal, tl.trans(weight), input_precision, projected)
    offsets = _projected_offsets(rows, heads, rows_per_batch, H, output_layout)
    if output_layout == "head_major":
        tl.store(output_ptr + offsets, tl.trans(projected), head_mask[:, None] & row_mask[None, :])
    else:
        tl.store(output_ptr + offsets, projected, row_mask[:, None] & head_mask[None, :])


@triton.jit
def _normalized_gradient(
    upstream_ptr,
    projection,
    rows,
    row_mask,
    columns,
    column_mask,
    rows_per_batch,
    channels,
    num_heads,
    block_heads: tl.constexpr,
    output_layout: tl.constexpr,
    upstream_head_stride,
    upstream_negative: tl.constexpr,
    input_precision: tl.constexpr,
    first_upstream=None,
    single_batch: tl.constexpr = False,
):
    normal = tl.zeros((rows.shape[0], columns.shape[0]), tl.float32)
    lanes = tl.arange(0, block_heads)
    # The first head tile can be shared across channels or with the projection gradient.
    if first_upstream is not None:
        weights = _load_projection(projection, lanes, lanes < num_heads, columns, column_mask, channels)
        normal = _projection_dot(first_upstream, weights.to(first_upstream.dtype), input_precision, normal)
    first: tl.constexpr = 0 if first_upstream is None else block_heads
    for start in range(first, tl.cast(num_heads, tl.int64), block_heads):
        heads = start + lanes
        head_mask = heads < num_heads
        upstream = _projected_gradient(
            upstream_ptr,
            rows,
            row_mask,
            heads,
            head_mask,
            rows_per_batch,
            num_heads,
            output_layout,
            upstream_head_stride,
            upstream_negative,
            single_batch,
        )
        weights = _load_projection(projection, heads, head_mask, columns, column_mask, channels).to(upstream.dtype)
        normal = _projection_dot(upstream, weights, input_precision, normal)
    return normal.to(projection.dtype.element_ty).to(tl.float32)


@triton.jit
def _scale_normalized_gradient(normal, norm_weight, columns, column_mask):
    weight = tl.load(norm_weight + columns, mask=column_mask, other=0.0).to(tl.float32)
    return tl.where(column_mask[None, :], normal * weight[None, :], 0.0)


@triton.jit
def _input_gradient(scaled, standardized, average, correction, rstd):
    return rstd[:, None] * (scaled - average[:, None] - standardized * correction[:, None])


@triton.jit
def _norm_projection_backward_inputs(
    upstream_ptr,
    projection_ptr,
    grad_pair_ptr,
    pair_ptr,
    norm_weight_ptr,
    statistics_ptr,
    M,
    rows_per_batch,
    K: tl.constexpr,
    H: tl.constexpr,
    eps: tl.constexpr,
    output_layout: tl.constexpr,
    upstream_head_stride,
    upstream_negative: tl.constexpr,
    write_statistics: tl.constexpr,
    need_pair: tl.constexpr,
    corrections_ptr,
    single_batch: tl.constexpr,
    block_m: tl.constexpr,
    block_k: tl.constexpr,
    block_h: tl.constexpr,
    input_precision: tl.constexpr,
    program_start=None,
) -> None:
    rows = paged_program_id(program_start) * block_m + tl.arange(0, block_m)
    row_mask = rows < M
    if K <= block_k:
        columns = tl.arange(0, block_k)
        column_mask = columns < K
        tile = _pair_tile(pair_ptr, rows, row_mask, columns, column_mask, K)
        centered, rstd, state = _tile_ln_state(tile, pair_ptr, rows, row_mask, column_mask, K, eps)
        if write_statistics:
            store_layer_norm_state(statistics_ptr, rows, M, row_mask, state)
        if need_pair:
            gradient = _normalized_gradient(
                upstream_ptr,
                projection_ptr,
                rows,
                row_mask,
                columns,
                column_mask,
                rows_per_batch,
                K,
                H,
                block_h,
                output_layout,
                upstream_head_stride,
                upstream_negative,
                input_precision,
            )
            standardized = centered * rstd[:, None]
            scaled = _scale_normalized_gradient(gradient, norm_weight_ptr, columns, column_mask)
            average = tl.sum(scaled, axis=1) / K
            correction = tl.sum(scaled * standardized, axis=1) / K
            result = _input_gradient(scaled, standardized, average, correction, rstd)
            tl.store(
                grad_pair_ptr + rows[:, None] * K + columns[None, :],
                result,
                row_mask[:, None] & column_mask[None, :],
            )
    else:
        state = layer_norm_state(pair_ptr, rows * K, row_mask, K, block_k, eps)
        if write_statistics:
            store_layer_norm_state(statistics_ptr, rows, M, row_mask, state)
        if need_pair:
            _, _, rstd = state
            lanes = tl.arange(0, block_k)
            first_heads = tl.arange(0, block_h)
            first_upstream = _projected_gradient(
                upstream_ptr,
                rows,
                row_mask,
                first_heads,
                first_heads < H,
                rows_per_batch,
                H,
                output_layout,
                upstream_head_stride,
                upstream_negative,
                single_batch,
            )
            sum_scaled = tl.zeros(rows.shape, tl.float32)
            sum_centered = tl.zeros(rows.shape, tl.float32)
            for start in range(0, tile_loop_bound(K, block_k), block_k):
                columns = start + lanes
                keep = columns < K
                normal = _normalized_gradient(
                    upstream_ptr,
                    projection_ptr,
                    rows,
                    row_mask,
                    columns,
                    keep,
                    rows_per_batch,
                    K,
                    H,
                    block_h,
                    output_layout,
                    upstream_head_stride,
                    upstream_negative,
                    input_precision,
                    first_upstream=first_upstream,
                    single_batch=single_batch,
                )
                scaled = _scale_normalized_gradient(normal, norm_weight_ptr, columns, keep)
                pair_tile = _pair_tile(pair_ptr, rows, row_mask, columns, keep, K)
                normalized = tl.where(keep[None, :], layer_norm_value(pair_tile, state), 0.0)
                sum_scaled += tl.sum(scaled, axis=1)
                sum_centered += tl.sum(scaled * normalized, axis=1)
            average = sum_scaled / K
            correction = sum_centered / K
            if corrections_ptr is not None:
                tl.store(corrections_ptr + rows, average, mask=row_mask)
                tl.store(corrections_ptr + rows + M, correction, mask=row_mask)
                return
            for start in range(0, tile_loop_bound(K, block_k), block_k):
                columns = start + lanes
                keep = columns < K
                normal = _normalized_gradient(
                    upstream_ptr,
                    projection_ptr,
                    rows,
                    row_mask,
                    columns,
                    keep,
                    rows_per_batch,
                    K,
                    H,
                    block_h,
                    output_layout,
                    upstream_head_stride,
                    upstream_negative,
                    input_precision,
                    first_upstream=first_upstream,
                    single_batch=single_batch,
                )
                scaled = _scale_normalized_gradient(normal, norm_weight_ptr, columns, keep)
                pair_tile = _pair_tile(pair_ptr, rows, row_mask, columns, keep, K)
                normalized = layer_norm_value(pair_tile, state)
                result = _input_gradient(scaled, normalized, average, correction, rstd)
                tl.store(
                    grad_pair_ptr + rows[:, None] * K + columns[None, :],
                    result,
                    row_mask[:, None] & keep[None, :],
                )


@triton.jit
def _norm_projection_parameter_backward(
    upstream_ptr,
    pair_ptr,
    norm_weight_ptr,
    norm_bias_ptr,
    projection_weight_ptr,
    statistics_ptr,
    partials_ptr,
    corrections_ptr,
    grad_pair_ptr,
    M,
    rows_per_batch,
    K: tl.constexpr,
    H: tl.constexpr,
    num_splits: tl.constexpr,
    has_norm_bias: tl.constexpr,
    output_layout: tl.constexpr,
    upstream_head_stride,
    upstream_negative: tl.constexpr,
    need_norm_weight: tl.constexpr,
    need_norm_bias: tl.constexpr,
    need_projection_weight: tl.constexpr,
    block_m: tl.constexpr,
    block_k: tl.constexpr,
    block_h: tl.constexpr,
    projection_compute_type: tl.constexpr,
    input_precision: tl.constexpr,
    single_batch: tl.constexpr = False,
) -> None:
    # Adjacent CTAs consume the same projected gradients and statistics across channels.
    linear = feature_tile_id() * num_splits + tl.program_id(0)
    channel_blocks = tl.cdiv(tl.cast(K, tl.int64), block_k)
    head_block = linear // (channel_blocks * num_splits)
    split, k_block = (linear // channel_blocks) % num_splits, linear % channel_blocks
    if need_projection_weight:
        if head_block * block_h >= H:
            return
    else:
        if head_block > 0:
            return
    owns_affine = (H <= block_h) or (head_block == 0)
    columns = k_block * block_k + tl.arange(0, block_k)
    heads = head_block * block_h + tl.arange(0, block_h)
    column_mask, head_mask = columns < K, heads < H
    row_offsets = tl.arange(0, block_m)
    if need_norm_weight:
        grad_norm_w = tl.zeros((block_k,), tl.float32)
    if need_norm_bias:
        grad_norm_b = tl.zeros((block_k,), tl.float32)
    if need_projection_weight:
        grad_projection_w = tl.zeros((block_h, block_k), tl.float32)

    for row_start in range(split * block_m, tl.cast(M, tl.int64), num_splits * block_m):
        rows = row_start + row_offsets
        row_mask = rows < M
        if need_norm_weight or need_projection_weight:
            pair = _pair_tile(pair_ptr, rows, row_mask, columns, column_mask, K)
            state = load_layer_norm_state(statistics_ptr, rows, M, row_mask)
            normalized = tl.where(column_mask[None, :], layer_norm_value(pair, state), 0.0)
        if need_projection_weight:
            upstream = _projected_gradient(
                upstream_ptr,
                rows,
                row_mask,
                heads,
                head_mask,
                rows_per_batch,
                H,
                output_layout,
                upstream_head_stride,
                upstream_negative,
                single_batch,
            )
            pair_norm = _normalized_tile(
                normalized,
                norm_weight_ptr,
                norm_bias_ptr,
                columns,
                column_mask,
                projection_compute_type,
                has_norm_bias,
            )
            grad_projection_w = _projection_dot(tl.trans(upstream), pair_norm, input_precision, grad_projection_w)
        if need_norm_weight or need_norm_bias:
            if owns_affine:
                grad_norm = _normalized_gradient(
                    upstream_ptr,
                    projection_weight_ptr,
                    rows,
                    row_mask,
                    columns,
                    column_mask,
                    rows_per_batch,
                    K,
                    H,
                    block_h,
                    output_layout,
                    upstream_head_stride,
                    upstream_negative,
                    input_precision,
                    first_upstream=upstream if need_projection_weight else None,
                    single_batch=single_batch,
                )
                if grad_pair_ptr is not None:
                    average = tl.load(corrections_ptr + rows, mask=row_mask, other=0.0)
                    correction = tl.load(corrections_ptr + rows + M, mask=row_mask, other=0.0)
                    scaled = _scale_normalized_gradient(grad_norm, norm_weight_ptr, columns, column_mask)
                    result = _input_gradient(scaled, normalized, average, correction, state[2])
                    tl.store(
                        grad_pair_ptr + rows[:, None] * K + columns[None, :],
                        result,
                        row_mask[:, None] & column_mask[None, :],
                    )
                valid_grad = tl.where(row_mask[:, None] & column_mask[None, :], grad_norm, 0.0)
                if need_norm_weight:
                    grad_norm_w += tl.sum(valid_grad * normalized, axis=0)
                if need_norm_bias:
                    grad_norm_b += tl.sum(valid_grad, axis=0)

    affine_rows: tl.constexpr = (1 if need_norm_weight else 0) + (1 if need_norm_bias else 0)
    if need_projection_weight:
        width = (affine_rows + H) * K
    else:
        width = affine_rows * K
    base = split * width
    if need_norm_weight:
        if owns_affine:
            tl.store(partials_ptr + base + columns, grad_norm_w, mask=column_mask)
    if need_norm_bias:
        bias_row: tl.constexpr = 1 if need_norm_weight else 0
        if owns_affine:
            tl.store(partials_ptr + base + bias_row * K + columns, grad_norm_b, mask=column_mask)
    if need_projection_weight:
        tl.store(
            partials_ptr + base + affine_rows * K + heads[:, None] * K + columns[None, :],
            grad_projection_w,
            mask=head_mask[:, None] & column_mask[None, :],
        )


@triton.jit
def _norm_projection_reduce(
    partials_ptr,
    grad_norm_weight_ptr,
    grad_norm_bias_ptr,
    grad_projection_weight_ptr,
    num_splits,
    channels: tl.constexpr,
    projection_channels: tl.constexpr,
    need_norm_weight: tl.constexpr,
    need_norm_bias: tl.constexpr,
    need_projection_weight: tl.constexpr,
    block_columns: tl.constexpr,
    block_splits: tl.constexpr,
    projection_compute_type: tl.constexpr,
    program_start=None,
) -> None:
    columns = paged_program_id(program_start) * block_columns + tl.arange(0, block_columns)
    weight_width: tl.constexpr = channels if need_norm_weight else 0
    bias_width: tl.constexpr = channels if need_norm_bias else 0
    affine_width: tl.constexpr = weight_width + bias_width
    width: tl.constexpr = affine_width + (projection_channels * channels if need_projection_weight else 0)
    if block_splits == 1:
        reduced = tl.zeros((block_columns,), tl.float32)
        for row in range(0, num_splits):
            values = tl.load(
                partials_ptr + row * width + columns,
                mask=columns < width,
                other=0.0,
            ).to(tl.float32)
            reduced += values
    else:
        split = tl.arange(0, block_splits).to(tl.int64)
        accumulator = tl.zeros((block_splits, block_columns), tl.float32)
        for start in range(0, num_splits, block_splits):
            rows = start + split
            values = tl.load(
                partials_ptr + rows[:, None] * width + columns[None, :],
                mask=(rows[:, None] < num_splits) & (columns[None, :] < width),
                other=0.0,
            ).to(tl.float32)
            accumulator += values
        reduced = tl.sum(accumulator, axis=0)
    if need_norm_weight:
        tl.store(grad_norm_weight_ptr + columns, reduced, mask=columns < weight_width)
    if need_norm_bias:
        tl.store(
            grad_norm_bias_ptr + columns - weight_width,
            reduced,
            mask=(columns >= weight_width) & (columns < affine_width),
        )
    if need_projection_weight:
        if projection_compute_type != grad_projection_weight_ptr.dtype.element_ty:
            reduced = reduced.to(projection_compute_type).to(tl.float32)
        tl.store(
            grad_projection_weight_ptr + columns - affine_width,
            reduced,
            mask=(columns >= affine_width) & (columns < width),
        )
