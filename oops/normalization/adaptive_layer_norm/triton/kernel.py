# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import triton
import triton.language as tl

from oops.core.triton import (
    add_rn,
    tile_loop_bound,
)
from oops.normalization.layer_norm.triton.backend import (
    layer_norm_apply_rstd,
    layer_norm_row_bases,
    layer_norm_state,
    layer_norm_value,
    load_layer_norm_state,
    store_layer_norm_state,
)

from .sigmoid import _multiply_sigmoid, _sigmoid_decay_parts, _signed_sigmoid_decay


@triton.jit
def _adaptive_layer_norm_forward(
    input_ptr,
    conditioning_ptr,
    projection_ptr,
    scale_bias_ptr,
    out_ptr,
    input_statistics_ptr,
    input_rstd_offset,
    num_rows,
    row_start,
    sample_size,
    query_size,
    hidden_size: tl.constexpr,
    conditioning_size: tl.constexpr,
    shared_conditioning: tl.constexpr,
    block_rows: tl.constexpr,
    block_channels: tl.constexpr,
    block_reduction: tl.constexpr,
    input_precision: tl.constexpr,
    use_tma: tl.constexpr,
    channel_tiles: tl.constexpr,
    logit_ptr=None,
    sample_span: tl.constexpr = 0,
    row_rounds: tl.constexpr = 1,
    channel_rounds: tl.constexpr = 1,
) -> None:
    if shared_conditioning:
        sample_size = tl.cast(sample_size, tl.int64)
        query_size = tl.cast(query_size, tl.int64)
    # Adjacent CTAs share a normalized conditioning tile across the channel fan-out.
    tile = tl.program_id(1).to(tl.int64) * tl.num_programs(0) + tl.program_id(0)
    for row_round in range(row_rounds):
        row_tile = tile // channel_tiles
        if row_rounds > 1:
            row_tile += tl.cast(row_round, tl.int64) * tl.num_programs(0)
        rows = row_tile * block_rows + tl.arange(0, block_rows)
        row_mask = rows < num_rows
        source = rows + tl.cast(row_start, tl.int64)
        for channel_round in range(channel_rounds):
            channel_tile = tile % channel_tiles
            if channel_rounds > 1:
                channel_tile += tl.cast(channel_round, tl.int64) * tl.num_programs(1)
            conditioning_extent: tl.constexpr = block_reduction * (
                (conditioning_size + block_reduction - 1) // block_reduction
            )
            channels = channel_tile * block_channels + tl.arange(0, block_channels)
            channel_mask = channels < hidden_size

            cache_row_mask = row_mask
            if sample_span > 0:
                cache_row_mask = row_mask & (tl.program_id(2) == 0)
            scale = tl.zeros([block_rows, block_channels], dtype=tl.float32)
            shift = tl.zeros([block_rows, block_channels], dtype=tl.float32)
            if conditioning_size:
                for start in tl.range(0, tile_loop_bound(conditioning_extent, block_reduction), block_reduction):
                    if use_tma:
                        m = tl.cast(row_tile * block_rows, tl.int32)
                        n = tl.cast(channel_tile * block_channels, tl.int32)
                        k = tl.cast(start, tl.int32)
                        conditioning_dot = conditioning_ptr.load([m, k])
                        scale_weight = tl.trans(projection_ptr.load([n, k]))
                        shift_weight = tl.trans(projection_ptr.load([hidden_size + n, k]))
                    else:
                        cond_offsets = tl.arange(0, block_reduction).to(tl.int64) + start
                        cond_mask = cond_offsets < conditioning_size
                        conditioning_dot = tl.load(
                            conditioning_ptr + rows[:, None] * conditioning_size + cond_offsets[None, :],
                            mask=row_mask[:, None] & cond_mask[None, :],
                            other=0.0,
                        )
                        scale_weight = tl.load(
                            projection_ptr + channels[None, :] * conditioning_size + cond_offsets[:, None],
                            mask=cond_mask[:, None] & channel_mask[None, :],
                            other=0.0,
                        )
                        shift_weight = tl.load(
                            projection_ptr
                            + (hidden_size + channels[None, :]) * conditioning_size
                            + cond_offsets[:, None],
                            mask=cond_mask[:, None] & channel_mask[None, :],
                            other=0.0,
                        )
                    scale = tl.dot(
                        conditioning_dot, scale_weight, acc=scale, out_dtype=tl.float32, input_precision=input_precision
                    )
                    shift = tl.dot(
                        conditioning_dot, shift_weight, acc=shift, out_dtype=tl.float32, input_precision=input_precision
                    )

            scale_bias = tl.load(scale_bias_ptr + channels, mask=channel_mask, other=0.0).to(tl.float32)
            logit = add_rn(scale, scale_bias[None, :])
            decay, inverse, negative = _sigmoid_decay_parts(_signed_sigmoid_decay(logit))
            active = row_mask[:, None] & channel_mask[None, :]
            if logit_ptr is not None:
                tl.store(
                    logit_ptr + source[:, None] * hidden_size + channels[None, :],
                    logit,
                    cache_row_mask[:, None] & channel_mask[None, :],
                )
            sample_begin = 0
            sample_end = sample_size if shared_conditioning else 1
            if sample_span > 0:
                sample_begin = tl.program_id(2).to(tl.int64) * sample_span
                sample_end = tl.minimum(sample_begin + sample_span, sample_end)
            for sample in range(sample_begin, sample_end):
                activation_rows = source
                if shared_conditioning:
                    activation_rows = (source // query_size * sample_size + sample) * query_size + source % query_size
                base = activation_rows * hidden_size
                state = load_layer_norm_state(input_statistics_ptr, activation_rows, input_rstd_offset, row_mask)
                input_value = tl.load(input_ptr + base[:, None] + channels[None, :], active, 0).to(tl.float32)
                normalized = layer_norm_value(input_value, state)
                gated = _multiply_sigmoid(normalized, decay, inverse, negative)
                output = add_rn(gated, shift) if conditioning_size else gated
                tl.store(out_ptr + base[:, None] + channels[None, :], output, active)


@triton.jit
def _prepare_normalization(
    input_ptr,
    conditioning_ptr,
    norm_ptr,
    affine_ptr,
    statistics_ptr,
    condition_statistics_ptr,
    input_rows,
    condition_rows,
    row_start,
    page_rows,
    input_blocks,
    hidden_size: tl.constexpr,
    conditioning_size: tl.constexpr,
    input_eps: tl.constexpr,
    conditioning_eps: tl.constexpr,
    input_block_rows: tl.constexpr,
    conditioning_block_rows: tl.constexpr,
    input_block: tl.constexpr,
    conditioning_block: tl.constexpr,
    rounds: tl.constexpr,
):
    # Independent CTA ranges compute the two row reductions once, before the projection fans out.
    for index in range(rounds):
        tile = tl.program_id(0).to(tl.int64)
        if rounds > 1:
            tile += tl.cast(index, tl.int64) * tl.num_programs(0)
        if tile < input_blocks:
            x_rows = tile * input_block_rows + tl.arange(0, input_block_rows)
            x_live = x_rows < input_rows
            x_state = layer_norm_state(input_ptr, x_rows * hidden_size, x_live, hidden_size, input_block, input_eps)
            store_layer_norm_state(statistics_ptr, x_rows, input_rows, x_live, x_state)
        elif conditioning_size:
            rows = (tile - input_blocks) * conditioning_block_rows + tl.arange(0, conditioning_block_rows)
            live = rows < page_rows
            source = rows + tl.cast(row_start, tl.int64)
            bases = source * conditioning_size
            state = layer_norm_state(
                conditioning_ptr, bases, live, conditioning_size, conditioning_block, conditioning_eps
            )
            if condition_statistics_ptr is not None:
                store_layer_norm_state(condition_statistics_ptr, source, condition_rows, live, state)
            for start in range(0, tile_loop_bound(conditioning_size, conditioning_block), conditioning_block):
                columns = tl.cast(start, tl.int64) + tl.arange(0, conditioning_block)
                offsets = bases[:, None] + columns[None, :]
                active = live[:, None] & (columns < conditioning_size)[None, :]
                values = tl.load(conditioning_ptr + offsets, active, 0).to(tl.float32)
                normalized = layer_norm_value(values, state)
                if norm_ptr is not None:
                    weight = tl.load(norm_ptr + columns, columns < conditioning_size, 0).to(tl.float32)
                    normalized *= weight[None, :]
                tl.store(affine_ptr + rows[:, None] * conditioning_size + columns[None, :], normalized, active)


@triton.jit
def _cotangent_row_base(row, width: tl.constexpr, strides):
    return layer_norm_row_bases(row, width, True, strides[0], strides[1], strides[2])


@triton.jit
def _cotangent_tile_offsets(base, columns, upstream_address):
    if upstream_address is None:
        offsets = base[:, None] + columns[None, :]
    else:
        upstream_base, upstream_stride = upstream_address
        offsets = upstream_base[:, None] + columns[None, :].to(tl.int64) * upstream_stride
    return offsets


@triton.jit
def _activation_gradient_tile(
    upstream_ptr,
    input_ptr,
    weight_ptr,
    base,
    weight_base,
    row_mask,
    columns,
    width: tl.constexpr,
    state,
    has_weight: tl.constexpr,
    sigmoid_weight: tl.constexpr = False,
    upstream_address=None,
):
    offsets = base[:, None] + columns[None, :]
    active = row_mask[:, None] & (columns < width)[None, :]
    upstream = tl.load(upstream_ptr + _cotangent_tile_offsets(base, columns, upstream_address), active, 0).to(
        tl.float32
    )
    if has_weight:
        weight = tl.load(weight_ptr + weight_base[:, None] + columns[None, :], active, 0).to(tl.float32)
        if sigmoid_weight:
            decay, inverse, negative = _sigmoid_decay_parts(_signed_sigmoid_decay(weight))
            upstream = _multiply_sigmoid(upstream, decay, inverse, negative)
        else:
            upstream *= weight
    x = tl.load(input_ptr + offsets, active, 0).to(tl.float32)
    normalized = tl.where(active, layer_norm_value(x, state), 0.0)
    return upstream, normalized, offsets, active


@triton.jit
def _store_activation_gradient(
    upstream_ptr,
    input_ptr,
    weight_ptr,
    out_ptr,
    base,
    weight_base,
    row_mask,
    width: tl.constexpr,
    block: tl.constexpr,
    state,
    initial_upstream,
    initial_normalized,
    initial_offsets,
    initial_active,
    has_weight: tl.constexpr,
    sigmoid_weight: tl.constexpr = False,
    upstream_address=None,
):
    columns = tl.arange(0, block)
    grad_sum = tl.sum(initial_upstream, 1)
    projection = tl.sum(initial_upstream * initial_normalized, 1)
    for first in range(block, tile_loop_bound(width, block), block):
        upstream, normalized, _, _ = _activation_gradient_tile(
            upstream_ptr,
            input_ptr,
            weight_ptr,
            base,
            weight_base,
            row_mask,
            first + columns,
            width,
            state,
            has_weight,
            sigmoid_weight,
            upstream_address,
        )
        grad_sum += tl.sum(upstream, 1)
        projection += tl.sum(upstream * normalized, 1)
    average_grad = grad_sum[:, None] / width
    average_projection = projection[:, None] / width
    tl.store(
        out_ptr + initial_offsets,
        layer_norm_apply_rstd(initial_upstream - average_grad - initial_normalized * average_projection, state),
        initial_active,
    )
    for first in range(block, tile_loop_bound(width, block), block):
        upstream, normalized, offsets, active = _activation_gradient_tile(
            upstream_ptr,
            input_ptr,
            weight_ptr,
            base,
            weight_base,
            row_mask,
            first + columns,
            width,
            state,
            has_weight,
            sigmoid_weight,
            upstream_address,
        )
        tl.store(
            out_ptr + offsets,
            layer_norm_apply_rstd(upstream - average_grad - normalized * average_projection, state),
            active,
        )


@triton.jit
def _adaptive_layer_norm_conditioning_backward(
    upstream_ptr,
    conditioning_ptr,
    norm_weight_ptr,
    cache_ptr,
    grad_conditioning_ptr,
    grad_norm_partial_ptr,
    total_blocks,
    rows,
    row_start,
    channels: tl.constexpr,
    block_rows: tl.constexpr,
    block_channels: tl.constexpr,
    has_norm_weight: tl.constexpr,
    need_conditioning: tl.constexpr,
    need_norm: tl.constexpr,
    mean_offset: tl.constexpr,
    rstd_offset: tl.constexpr,
    channel_rounds: tl.constexpr = 1,
):
    pid = tl.program_id(0).to(tl.int64)
    programs = tl.num_programs(0).to(tl.int64)
    local_rows = tl.arange(0, block_rows)
    weight_base = tl.full((block_rows,), 0, tl.int64)
    for channel_round in range(channel_rounds):
        tile = tl.program_id(1).to(tl.int64)
        if channel_rounds > 1:
            tile += tl.cast(channel_round, tl.int64) * tl.num_programs(1)
        c = tile * block_channels + tl.arange(0, block_channels)
        if need_norm:
            partial = grad_norm_partial_ptr + pid * channels + c
            norm_accum = tl.load(partial, (row_start != 0) & (c < channels), 0.0)
        for row_block in range(pid, tl.cast(total_blocks, tl.int64), programs):
            r = row_block * block_rows + local_rows
            base = r * channels
            row_mask = r < rows
            state = load_layer_norm_state(cache_ptr + mean_offset, r, rstd_offset - mean_offset, row_mask)
            upstream, normalized, offsets, active = _activation_gradient_tile(
                upstream_ptr,
                conditioning_ptr,
                norm_weight_ptr,
                base,
                weight_base,
                row_mask,
                c,
                channels,
                state,
                False,
            )
            if need_conditioning:
                if tile == 0:
                    upstream_scaled = upstream
                    if has_norm_weight:
                        weight = tl.load(norm_weight_ptr + c, c < channels, 0).to(tl.float32)
                        upstream_scaled *= weight[None, :]
                    _store_activation_gradient(
                        upstream_ptr,
                        conditioning_ptr,
                        norm_weight_ptr,
                        grad_conditioning_ptr,
                        base,
                        weight_base,
                        row_mask,
                        channels,
                        block_channels,
                        state,
                        upstream_scaled,
                        normalized,
                        offsets,
                        active,
                        has_norm_weight,
                    )
            if need_norm:
                norm_accum += tl.sum(tl.where(active, upstream * normalized, 0.0), 0)
        if need_norm:
            tl.store(partial, norm_accum, c < channels)
