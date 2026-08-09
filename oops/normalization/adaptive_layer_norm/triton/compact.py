# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from oops.core.math import ceil_div, next_power_of_two
from oops.runtime import CUDA_MAX_GRID_YZ
from oops.runtime.weight_gradient import dense_weight_gradient

from ...layer_norm.triton.backend import (
    layer_norm_row_addressing,
    layer_norm_value,
    load_layer_norm_state,
)
from ..layout import _resolve_adaptive_layer_norm_operands
from . import kernel, source_owned
from .generic import _launch_forward
from .kernel import (
    _cotangent_row_base,
    _cotangent_tile_offsets,
    _store_activation_gradient,
)
from .projection import _launch_conditioning_projection_backward
from .schedule import _row_grid
from .sigmoid import _multiply_sigmoid, _multiply_sigmoid_derivative, _sigmoid_decay_parts, _signed_sigmoid_decay

_BACKWARD_WORKSPACE_BYTES = 256 << 20


@triton.jit
def _point_backward(
    upstream_ptr,
    input_ptr,
    cache_ptr,
    dx_ptr,
    projection_ptr,
    bias_partial_ptr,
    total_blocks,
    rows,
    row_start,
    samples,
    queries,
    channels: tl.constexpr,
    block_rows: tl.constexpr,
    block_channels: tl.constexpr,
    logit_offset: tl.constexpr,
    rstd_offset: tl.constexpr,
    shared: tl.constexpr,
    need_dx: tl.constexpr,
    need_projection: tl.constexpr,
    need_bias: tl.constexpr,
    channel_rounds: tl.constexpr,
    upstream_strides=None,
):
    pid = tl.program_id(0).to(tl.int64)
    programs = tl.num_programs(0).to(tl.int64)
    local_rows = tl.arange(0, block_rows)
    last_sample = tl.cast(samples, tl.int64) if shared else 1
    for channel_round in range(channel_rounds):
        tile = tl.program_id(1).to(tl.int64)
        if channel_rounds > 1:
            tile += tl.cast(channel_round, tl.int64) * tl.num_programs(1)
        columns = tile * block_channels + tl.arange(0, block_channels)
        if need_bias:
            partial = bias_partial_ptr + pid * channels + columns
            bias_accum = tl.load(partial, (row_start != 0) & (columns < channels), 0.0)
        for row_block in range(pid, tl.cast(total_blocks, tl.int64), programs):
            page_row = row_block * block_rows + local_rows
            row_mask = page_row < rows
            source = page_row + tl.cast(row_start, tl.int64)
            logit_base = logit_offset + source * channels
            active = row_mask[:, None] & (columns < channels)[None, :]
            logit = tl.load(cache_ptr + logit_base[:, None] + columns[None, :], active, 0)
            decay, inverse, negative = _sigmoid_decay_parts(_signed_sigmoid_decay(logit))
            scale_sum = tl.full((block_rows, block_channels), 0, tl.float32)
            shift_sum = tl.full((block_rows, block_channels), 0, tl.float32)
            for sample in range(0, last_sample):
                row = source
                if shared:
                    row = (source // queries * samples + sample) * queries + source % queries
                base = row * channels
                offset = base[:, None] + columns[None, :]
                upstream_address = None
                if upstream_strides is not None:
                    upstream_address = (_cotangent_row_base(row, channels, upstream_strides), upstream_strides[3])
                upstream = tl.load(
                    upstream_ptr + _cotangent_tile_offsets(base, columns, upstream_address), active, 0
                ).to(tl.float32)
                value = tl.load(input_ptr + offset, active, 0).to(tl.float32)
                state = load_layer_norm_state(cache_ptr, row, rstd_offset, row_mask)
                normalized = tl.where(active, layer_norm_value(value, state), 0.0)
                if need_dx:
                    if tile == 0:
                        gradient = _multiply_sigmoid(upstream, decay, inverse, negative)
                        _store_activation_gradient(
                            upstream_ptr,
                            input_ptr,
                            cache_ptr,
                            dx_ptr,
                            base,
                            logit_base,
                            row_mask,
                            channels,
                            block_channels,
                            state,
                            gradient,
                            normalized,
                            offset,
                            active,
                            True,
                            True,
                            upstream_address=upstream_address,
                        )
                if need_projection or need_bias:
                    scale_sum += _multiply_sigmoid_derivative(upstream, normalized, decay, inverse)
                if need_projection:
                    shift_sum += upstream
            if need_projection:
                offset = page_row[:, None] * (2 * channels) + columns[None, :]
                tl.store(projection_ptr + offset, scale_sum, active)
                tl.store(projection_ptr + offset + channels, shift_sum, active)
            if need_bias:
                bias_accum += tl.sum(scale_sum, 0)
        if need_bias:
            tl.store(partial, bias_accum, columns < channels)


@triton.jit
def _sum_partials(partials, output, tile, rows, width: tl.constexpr, block: tl.constexpr, columns: tl.constexpr):
    col = tile * columns + tl.arange(0, columns)
    total = tl.full((columns,), 0, tl.float32)
    for begin in range(0, rows, block):
        row = begin + tl.arange(0, block).to(tl.int64)
        active = (row < rows)[:, None] & (col < width)[None, :]
        values = tl.load(partials + row[:, None] * width + col[None, :], active, 0)
        total += tl.sum(values, 0)
    tl.store(output + col, total, col < width)


@triton.jit
def _finish_parameters(
    bias_partial_ptr,
    norm_partial_ptr,
    bias_out_ptr,
    norm_out_ptr,
    bias_rows,
    norm_rows,
    channels: tl.constexpr,
    cond_width: tl.constexpr,
    block: tl.constexpr,
    columns: tl.constexpr,
    need_bias: tl.constexpr,
    tiles: tl.constexpr,
    rounds: tl.constexpr,
):
    bias_tiles: tl.constexpr = tl.cdiv(channels, columns) if need_bias else 0
    for round_idx in range(rounds):
        index = tl.program_id(0).to(tl.int64)
        if rounds > 1:
            index += tl.cast(round_idx, tl.int64) * tl.num_programs(0)
        if index < tiles:
            if index < bias_tiles:
                _sum_partials(bias_partial_ptr, bias_out_ptr, index, bias_rows, channels, block, columns)
            else:
                _sum_partials(norm_partial_ptr, norm_out_ptr, index - bias_tiles, norm_rows, cond_width, block, columns)


def _forward(
    input: Tensor,
    conditioning: Tensor,
    weight: Tensor,
    bias: Tensor,
    norm: Tensor | None,
    input_eps: float,
    conditioning_eps: float,
    plan: source_owned.CompactPlan,
) -> tuple[Tensor, tuple[Tensor, ...]]:
    input, conditioning, weight, bias, norm = _resolve_adaptive_layer_norm_operands(
        input, conditioning, weight, bias, norm
    )
    return _launch_forward(
        input,
        conditioning,
        weight,
        bias,
        norm,
        input_eps,
        conditioning_eps,
        plan.problem,
        plan.forward,
        (plan.shared_conditioning, plan.sample_size, plan.query_size),
        plan,
    )


def _backward(
    upstream: Tensor,
    input: Tensor,
    conditioning: Tensor,
    weight: Tensor,
    norm: Tensor | None,
    state: tuple[Tensor, ...],
    plan: source_owned.CompactPlan,
    projection_precision: str,
    *,
    output_dtypes: tuple[torch.dtype, torch.dtype, torch.dtype, torch.dtype, torch.dtype] | None = None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    need_dx, need_cond, need_weight, need_bias, need_norm = plan.needs
    p = plan.problem
    dtypes = (p.dtype,) * 5 if output_dtypes is None else output_dtypes
    width, k, rows = p.hidden_size, p.conditioning_size, p.conditioning_num_rows
    cond_vjp = k != 0 and (need_cond or need_norm)
    need_projection = k != 0 and (need_weight or cond_vjp)
    cache = state[0].resolve_neg().contiguous()
    input = input.resolve_neg().contiguous()
    if cond_vjp:
        conditioning = conditioning.resolve_neg().contiguous()
    if need_cond and k and norm is not None:
        norm = norm.resolve_neg().contiguous()
    if cond_vjp:
        weight = weight.resolve_neg()
    norm_pointer = input if norm is None else norm
    conditioning_rows = conditioning.view(-1, k) if cond_vjp else None

    dx = input.new_empty(input.shape, dtype=dtypes[0]) if need_dx else None
    dc = input.new_empty(conditioning.shape, dtype=dtypes[1]) if need_cond else None
    dw = input.new_empty((2 * width, 0), dtype=dtypes[2]) if need_weight and k == 0 else None
    db = input.new_empty((width,), dtype=dtypes[3]) if need_bias else None
    dn = input.new_empty((k,), dtype=dtypes[4]) if need_norm else None

    if not (need_dx or need_bias or need_projection):
        return dx, dc, dw, db, dn

    upstream, row_map = layer_norm_row_addressing(upstream, strided_columns=True)
    upstream_strides = None
    if not upstream.is_contiguous():
        _, inner_rows, inner_stride, outer_stride, _, _ = row_map
        if inner_rows == p.num_rows:
            inner_rows, inner_stride, outer_stride = 1, 0, inner_stride
        upstream_strides = (max(1, inner_rows), inner_stride, outer_stride, upstream.stride(-1))

    # Both projection adjoints consume the same page. Keep their accumulators in FP32 across pages.
    page_rows = rows
    if need_projection:
        row_bytes = 2 * width * p.dtype.itemsize + (4 * k if cond_vjp else 0)
        page_rows = min(rows, max(1, _BACKWARD_WORKSPACE_BYTES // row_bytes))
    launch_point_blocks = min(ceil_div(page_rows, plan.block_rows), plan.backward.max_partial_blocks)
    launch_cond_blocks = min(ceil_div(page_rows, plan.conditioning_block_rows), plan.backward.max_partial_blocks)
    feature_tiles = ceil_div(width, plan.block_channels) if need_projection or need_bias else 1
    feature_grid = min(feature_tiles, CUDA_MAX_GRID_YZ)
    finish_norm = need_norm and k != 0

    bias_partial = input.new_empty((launch_point_blocks, width), dtype=torch.float32) if need_bias else None
    norm_partial = input.new_empty((launch_cond_blocks, k), dtype=torch.float32) if finish_norm else None
    dq_buffer = input.new_empty((page_rows, 2 * width)) if need_projection else None
    cond_buffer = input.new_empty((page_rows, k), dtype=torch.float32) if cond_vjp else None
    for start in range(0, rows, page_rows):
        stop = min(rows, start + page_rows)
        count = stop - start
        dq = None if dq_buffer is None else dq_buffer[:count]
        _point_backward[(launch_point_blocks, feature_grid)](
            upstream,
            input,
            cache,
            input if dx is None else dx,
            input if dq is None else dq,
            input if bias_partial is None else bias_partial,
            ceil_div(count, plan.block_rows),
            count,
            start,
            plan.sample_size,
            plan.query_size,
            width,
            plan.block_rows,
            plan.block_channels,
            plan.logit_offset,
            plan.input_rstd_offset,
            plan.shared_conditioning,
            need_dx,
            need_projection,
            need_bias,
            ceil_div(feature_tiles, feature_grid),
            upstream_strides,
            num_warps=plan.backward.num_warps,
            enable_fp_fusion=False,
        )

        if dq is None:
            continue
        if need_weight:
            dw = dense_weight_gradient(
                dq,
                state[1][start:stop],
                input_precision=projection_precision,
                config=plan.backward.weight_gradient,
                accumulator=dw,
                output_dtype=torch.float32 if page_rows < rows else dtypes[2],
            )
        if cond_buffer is not None:
            cond_gradient = cond_buffer[:count]
            _launch_conditioning_projection_backward(dq, weight, cond_gradient, projection_precision, plan)
            assert conditioning_rows is not None
            conditioning_tiles = ceil_div(k, plan.conditioning_block_channels) if finish_norm else 1
            conditioning_grid = min(conditioning_tiles, CUDA_MAX_GRID_YZ)
            kernel._adaptive_layer_norm_conditioning_backward[(launch_cond_blocks, conditioning_grid)](
                cond_gradient,
                conditioning_rows[start:stop],
                norm_pointer,
                cache[start:],
                input if dc is None else dc.view(-1, k)[start:stop],
                input if norm_partial is None else norm_partial,
                ceil_div(count, plan.conditioning_block_rows),
                count,
                start,
                k,
                plan.conditioning_block_rows,
                plan.conditioning_block_channels,
                norm is not None,
                need_cond,
                finish_norm,
                plan.conditioning_mean_offset,
                plan.conditioning_rstd_offset,
                ceil_div(conditioning_tiles, conditioning_grid),
                # Reuse the rounded scaled cotangent in both terms of the centered gradient.
                enable_fp_fusion=False,
                num_warps=plan.backward.num_warps,
            )

    if dw is not None:
        dw = dw.to(dtypes[2])
    if need_bias or finish_norm:
        columns = 16
        tiles = ceil_div(width, columns) * need_bias + ceil_div(k, columns) * finish_norm
        grid, rounds = _row_grid(tiles)
        reduce_block = min(
            plan.backward.parameter_block,
            next_power_of_two(max(launch_point_blocks if need_bias else 1, launch_cond_blocks if finish_norm else 1)),
        )
        _finish_parameters[(grid,)](
            input if bias_partial is None else bias_partial,
            input if norm_partial is None else norm_partial,
            input if db is None else db,
            input if dn is None else dn,
            launch_point_blocks,
            launch_cond_blocks,
            width,
            k,
            reduce_block,
            columns,
            need_bias,
            tiles,
            rounds,
            num_warps=plan.backward.parameter_num_warps,
        )
    return dx, dc, dw, db, dn
