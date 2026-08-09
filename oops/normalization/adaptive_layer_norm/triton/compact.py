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

import torch
import triton
import triton.language as tl
from torch import Tensor

from oops.core._math import _ceil_div, _next_power_of_two
from oops.runtime import CUDA_MAX_GRID_YZ
from oops.runtime.weight_gradient import dense_weight_gradient

from ...layer_norm.triton.backend import (
    layer_norm_epsilon,
    layer_norm_row_addressing,
    layer_norm_value,
    load_layer_norm_state,
)
from ..layout import _resolve_adaptive_layer_norm_operands
from . import kernel, source_owned
from .generic import _launch_input_statistics
from .kernel import (
    _cotangent_row_base,
    _cotangent_tile_offsets,
    _store_activation_gradient,
)
from .projection import _launch_conditioning_projection_backward
from .schedule import _row_grid, _tile_grid
from .sigmoid import _multiply_sigmoid, _multiply_sigmoid_derivative, _sigmoid_decay_parts, _signed_sigmoid_decay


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
            bias_accum = tl.full((block_channels,), 0.0, tl.float32)
        for row_block in range(pid, tl.cast(total_blocks, tl.int64), programs):
            source = row_block * block_rows + local_rows
            row_mask = source < rows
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
                offset = source[:, None] * (2 * channels) + columns[None, :]
                tl.store(projection_ptr + offset, scale_sum, active)
                tl.store(projection_ptr + offset + channels, shift_sum, active)
            if need_bias:
                bias_accum += tl.sum(scale_sum, 0)
        if need_bias:
            tl.store(bias_partial_ptr + pid * channels + columns, bias_accum, columns < channels)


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
    need_bias: tl.constexpr,
    elements: tl.constexpr,
    rounds: tl.constexpr,
):
    bias_extent: tl.constexpr = channels if need_bias else 0
    values = tl.arange(0, block).to(tl.int64)
    for round_idx in range(rounds):
        index = tl.program_id(0).to(tl.int64)
        if rounds > 1:
            index += tl.cast(round_idx, tl.int64) * tl.num_programs(0)
        if index < elements:
            if index < bias_extent:
                total = tl.full((), 0, tl.float32)
                for begin in range(0, bias_rows, block):
                    local = begin + values
                    total += tl.sum(tl.load(bias_partial_ptr + local * channels + index, local < bias_rows, 0), 0)
                tl.store(bias_out_ptr + index, total)
            else:
                column = index - bias_extent
                norm_total = tl.full((), 0, tl.float32)
                for begin in range(0, norm_rows, block):
                    local = begin + values
                    norm_total += tl.sum(
                        tl.load(norm_partial_ptr + local * cond_width + column, local < norm_rows, 0), 0
                    )
                tl.store(norm_out_ptr + column, norm_total)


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
    p, launch = plan.problem, plan.forward
    _, need_conditioning, need_weight, _, need_norm = plan.needs
    output = torch.empty_like(input)
    cache = input.new_empty((plan.cache_elements,), dtype=torch.float32)
    _launch_input_statistics(input, cache, plan.input_rstd_offset, input_eps, launch)
    affine = (
        input.new_empty((p.conditioning_num_rows, p.conditioning_size)) if need_weight and p.conditioning_size else None
    )
    logical_grid, sample_span = source_owned._source_grid(
        launch, p.conditioning_num_rows, plan.sample_size, plan.multiprocessors
    )
    launch_grid, rounds = _tile_grid(logical_grid[0], logical_grid[1])
    kernel._adaptive_layer_norm_forward.run(
        input,
        conditioning,
        weight,
        bias,
        weight if norm is None else norm,
        output,
        cache,
        plan.input_rstd_offset,
        p.conditioning_num_rows,
        plan.sample_size,
        plan.query_size,
        p.hidden_size,
        p.conditioning_size,
        layer_norm_epsilon(conditioning_eps, conditioning.dtype),
        norm is not None,
        plan.shared_conditioning,
        launch.block_rows,
        launch.block_channels,
        launch.block_reduction,
        input_precision=launch.input_precision,
        cache_state=True,
        cache_ptr=cache,
        logit_offset=plan.logit_offset,
        conditioning_mean_offset=plan.conditioning_mean_offset,
        conditioning_rstd_offset=plan.conditioning_rstd_offset,
        save_conditioning_affine=need_weight,
        save_conditioning_statistics=need_conditioning or need_norm,
        affine_ptr=cache if affine is None else affine,
        num_warps=launch.num_warps,
        num_stages=launch.num_stages,
        grid=(*launch_grid, logical_grid[2]),
        sample_span=sample_span,
        row_rounds=rounds[0],
        channel_rounds=rounds[1],
        warmup=False,
    )
    return output, (cache,) if affine is None else (cache, affine)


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
    dc_rows = dc.view(-1, k) if dc is not None and k else None

    if not (need_dx or need_bias or need_projection):
        return dx, dc, dw, db, dn

    upstream, row_map = layer_norm_row_addressing(upstream, strided_columns=True)
    upstream_strides = None
    if not upstream.is_contiguous():
        _, inner_rows, inner_stride, outer_stride, _, _ = row_map
        if inner_rows == p.num_rows:
            inner_rows, inner_stride, outer_stride = 1, 0, inner_stride
        upstream_strides = (max(1, inner_rows), inner_stride, outer_stride, upstream.stride(-1))

    total_point_blocks = _ceil_div(rows, plan.block_rows)
    launch_point_blocks = min(total_point_blocks, plan.max_partial_blocks)
    total_cond_blocks = _ceil_div(rows, plan.conditioning_block_rows)
    launch_cond_blocks = min(total_cond_blocks, plan.max_partial_blocks)

    feature_tiles = _ceil_div(width, plan.block_channels) if need_projection or need_bias else 1
    feature_grid = min(feature_tiles, CUDA_MAX_GRID_YZ)
    finish_norm = need_norm and k != 0

    dq = input.new_empty((rows, 2 * width)) if need_projection else None
    bias_partial = input.new_empty((launch_point_blocks, width), dtype=torch.float32) if need_bias else None

    _point_backward[(launch_point_blocks, feature_grid)](
        upstream,
        input,
        cache,
        input if dx is None else dx,
        input if dq is None else dq,
        input if bias_partial is None else bias_partial,
        total_point_blocks,
        rows,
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
        _ceil_div(feature_tiles, feature_grid),
        upstream_strides,
        num_warps=plan.num_warps,
        enable_fp_fusion=False,
    )

    norm_partial = None
    if dq is not None:
        if need_weight:
            dw = dense_weight_gradient(dq, state[1], input_precision=projection_precision, output_dtype=dtypes[2])
        cond_gradient = input.new_empty((rows, k), dtype=torch.float32) if cond_vjp else None
        if cond_gradient is not None:
            _launch_conditioning_projection_backward(dq, weight, cond_gradient, projection_precision, plan)
        del dq
        if cond_gradient is not None:
            norm_partial = input.new_empty((launch_cond_blocks, k), dtype=torch.float32) if finish_norm else None
            assert conditioning_rows is not None
            conditioning_tiles = _ceil_div(k, plan.conditioning_block_channels) if finish_norm else 1
            conditioning_grid = min(conditioning_tiles, CUDA_MAX_GRID_YZ)
            kernel._adaptive_layer_norm_conditioning_backward[(launch_cond_blocks, conditioning_grid)](
                cond_gradient,
                conditioning_rows,
                norm_pointer,
                cache,
                input if dc_rows is None else dc_rows,
                input if norm_partial is None else norm_partial,
                total_cond_blocks,
                rows,
                k,
                plan.conditioning_block_rows,
                plan.conditioning_block_channels,
                norm is not None,
                need_cond,
                finish_norm,
                plan.conditioning_mean_offset,
                plan.conditioning_rstd_offset,
                _ceil_div(conditioning_tiles, conditioning_grid),
                num_warps=plan.num_warps,
            )
            del cond_gradient

    if need_bias or finish_norm:
        elements = width * need_bias + k * finish_norm
        grid, rounds = _row_grid(elements)
        reduce_block = min(
            plan.parameter_block,
            _next_power_of_two(max(launch_point_blocks if need_bias else 1, launch_cond_blocks if finish_norm else 1)),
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
            need_bias,
            elements,
            rounds,
            num_warps=plan.parameter_num_warps,
        )
    return dx, dc, dw, db, dn
