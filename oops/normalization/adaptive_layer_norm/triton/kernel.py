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
    conditioning_norm_weight_ptr,
    out_ptr,
    input_statistics_ptr,
    input_rstd_offset,
    num_rows,
    sample_size,
    query_size,
    hidden_size: tl.constexpr,
    conditioning_size: tl.constexpr,
    conditioning_norm_eps: tl.constexpr,
    has_conditioning_norm_weight: tl.constexpr,
    shared_conditioning: tl.constexpr,
    block_rows: tl.constexpr,
    block_channels: tl.constexpr,
    block_reduction: tl.constexpr,
    input_precision: tl.constexpr,
    cache_state: tl.constexpr = False,
    cache_ptr=None,
    logit_offset: tl.constexpr = 0,
    conditioning_mean_offset: tl.constexpr = 0,
    conditioning_rstd_offset: tl.constexpr = 0,
    save_conditioning_affine: tl.constexpr = True,
    save_conditioning_statistics: tl.constexpr = True,
    affine_ptr=None,
    sample_span: tl.constexpr = 0,
    row_rounds: tl.constexpr = 1,
    channel_rounds: tl.constexpr = 1,
) -> None:
    if shared_conditioning:
        sample_size = tl.cast(sample_size, tl.int64)
        query_size = tl.cast(query_size, tl.int64)
    for row_round in range(row_rounds):
        row_tile = tl.program_id(0).to(tl.int64)
        if row_rounds > 1:
            row_tile += tl.cast(row_round, tl.int64) * tl.num_programs(0)
        rows = row_tile * block_rows + tl.arange(0, block_rows)
        row_mask = rows < num_rows
        for channel_round in range(channel_rounds):
            channel_tile = tl.program_id(1).to(tl.int64)
            if channel_rounds > 1:
                channel_tile += tl.cast(channel_round, tl.int64) * tl.num_programs(1)
            conditioning_extent: tl.constexpr = block_reduction * (
                (conditioning_size + block_reduction - 1) // block_reduction
            )
            channels = channel_tile * block_channels + tl.arange(0, block_channels)
            channel_mask = channels < hidden_size

            conditioning_rows = rows
            conditioning_row_offsets = conditioning_rows[:, None].to(tl.int64)

            cache_row_mask = row_mask
            if sample_span > 0:
                cache_row_mask = row_mask & (tl.program_id(2) == 0)
            scale = tl.zeros([block_rows, block_channels], dtype=tl.float32)
            shift = tl.zeros([block_rows, block_channels], dtype=tl.float32)
            if conditioning_size:
                conditioning_state = layer_norm_state(
                    conditioning_ptr,
                    conditioning_rows * conditioning_size,
                    row_mask,
                    conditioning_size,
                    block_reduction,
                    conditioning_norm_eps,
                )
                if cache_state and save_conditioning_statistics:
                    if channel_tile == 0:
                        store_layer_norm_state(
                            cache_ptr + conditioning_mean_offset,
                            conditioning_rows,
                            conditioning_rstd_offset - conditioning_mean_offset,
                            cache_row_mask,
                            conditioning_state,
                        )

                for start in tl.range(0, tile_loop_bound(conditioning_extent, block_reduction), block_reduction):
                    cond_offsets = tl.arange(0, block_reduction).to(tl.int64) + start
                    cond_mask = cond_offsets < conditioning_size
                    conditioning = tl.load(
                        conditioning_ptr + conditioning_row_offsets * conditioning_size + cond_offsets[None, :],
                        mask=row_mask[:, None] & cond_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    conditioning_norm = tl.where(
                        cond_mask[None, :], layer_norm_value(conditioning, conditioning_state), 0.0
                    )
                    if has_conditioning_norm_weight == 1:
                        conditioning_norm_weight = tl.load(
                            conditioning_norm_weight_ptr + cond_offsets, mask=cond_mask, other=0.0
                        ).to(tl.float32)
                        conditioning_norm *= conditioning_norm_weight[None, :]
                    scale_weight = tl.load(
                        projection_ptr + channels[None, :] * conditioning_size + cond_offsets[:, None],
                        mask=cond_mask[:, None] & channel_mask[None, :],
                        other=0.0,
                    )
                    shift_weight = tl.load(
                        projection_ptr + (hidden_size + channels[None, :]) * conditioning_size + cond_offsets[:, None],
                        mask=cond_mask[:, None] & channel_mask[None, :],
                        other=0.0,
                    )
                    if cache_state and save_conditioning_affine:
                        if channel_tile == 0:
                            tl.store(
                                affine_ptr + conditioning_row_offsets * conditioning_size + cond_offsets[None, :],
                                conditioning_norm,
                                mask=cache_row_mask[:, None] & cond_mask[None, :],
                            )
                    conditioning_dot = conditioning_norm.to(scale_weight.dtype)
                    scale = tl.dot(
                        conditioning_dot, scale_weight, acc=scale, out_dtype=tl.float32, input_precision=input_precision
                    )
                    shift = tl.dot(
                        conditioning_dot, shift_weight, acc=shift, out_dtype=tl.float32, input_precision=input_precision
                    )

            scale_bias = tl.load(scale_bias_ptr + channels, mask=channel_mask, other=0.0).to(tl.float32)
            logit = add_rn(scale, scale_bias[None, :])
            decay, inverse, negative = _sigmoid_decay_parts(_signed_sigmoid_decay(logit))
            logit_offsets = conditioning_row_offsets * hidden_size + channels[None, :]
            active = row_mask[:, None] & channel_mask[None, :]
            if cache_state:
                tl.store(
                    cache_ptr + logit_offset + logit_offsets,
                    logit,
                    cache_row_mask[:, None] & channel_mask[None, :],
                )
            sample_begin = 0
            sample_end = sample_size if shared_conditioning else 1
            if sample_span > 0:
                sample_begin = tl.program_id(2).to(tl.int64) * sample_span
                sample_end = tl.minimum(sample_begin + sample_span, sample_end)
            for sample in range(sample_begin, sample_end):
                activation_rows = rows
                if shared_conditioning:
                    activation_rows = (
                        (rows // query_size) * sample_size * query_size + sample * query_size + rows % query_size
                    )
                base = activation_rows * hidden_size
                state = load_layer_norm_state(input_statistics_ptr, activation_rows, input_rstd_offset, row_mask)
                input_value = tl.load(input_ptr + base[:, None] + channels[None, :], active, 0).to(tl.float32)
                normalized = layer_norm_value(input_value, state)
                gated = _multiply_sigmoid(normalized, decay, inverse, negative)
                output = add_rn(gated, shift) if conditioning_size else gated
                tl.store(out_ptr + base[:, None] + channels[None, :], output, active)


@triton.jit
def _store_activation_statistics(
    input_ptr,
    statistics_ptr,
    rows,
    num_rows,
    rstd_offset,
    width: tl.constexpr,
    block: tl.constexpr,
    eps: tl.constexpr,
):
    row_mask = rows < num_rows
    state = layer_norm_state(input_ptr, rows * width, row_mask, width, block, eps)
    store_layer_norm_state(statistics_ptr, rows, rstd_offset, row_mask, state)


@triton.jit
def _adaptive_layer_norm_input_statistics(
    input_ptr,
    statistics_ptr,
    num_rows,
    rstd_offset,
    width: tl.constexpr,
    eps: tl.constexpr,
    block_rows: tl.constexpr,
    block: tl.constexpr,
    row_rounds: tl.constexpr = 1,
):
    for row_round in range(row_rounds):
        row_tile = tl.program_id(0).to(tl.int64)
        if row_rounds > 1:
            row_tile += tl.cast(row_round, tl.int64) * tl.num_programs(0)
        rows = row_tile * block_rows + tl.arange(0, block_rows)
        _store_activation_statistics(input_ptr, statistics_ptr, rows, num_rows, rstd_offset, width, block, eps)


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
            norm_accum = tl.full((block_channels,), 0.0, tl.float32)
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
            tl.store(grad_norm_partial_ptr + pid * channels + c, norm_accum, c < channels)
