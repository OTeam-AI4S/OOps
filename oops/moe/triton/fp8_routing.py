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

from dataclasses import dataclass

import torch
import triton.language as tl
from torch import Tensor

from oops.core._math import _ceil_div, _next_power_of_two
from oops.matmul.triton.fp8_layout import (
    FP8_ROW_ALIGNMENT,
    FP8GroupLayout,
    FP8Operand,
    FP8Rows,
    aligned_fp8_channels,
)
from oops.matmul.triton.fp8_quantize import FP8_PRODUCER_ROWS, quantize_rows
from oops.runtime import INT32_MAX, cuda_device_context, unsupported
from oops.runtime.cuda import feature_grid

from . import fp8_routing_kernel as kernel
from .generic import _routing_scale
from .route_order import _routing_metadata

_TINY = torch.finfo(torch.float32).tiny
_E5_MAX = torch.finfo(torch.float8_e5m2).max
_E4_MAX = torch.finfo(torch.float8_e4m3fn).max
_COTANGENT_AMAX_COLUMNS = 2048
_COTANGENT_SCALE_BLOCK = 8192
_ALIGN_EXPERT_BLOCK = 1024


@dataclass(frozen=True, slots=True)
class FP8Route:
    order: Tensor
    inverse: Tensor
    layout: FP8GroupLayout


def _prepare_route(expert_indices: Tensor, num_experts: int) -> FP8Route:
    r"""Sort assignments and build fixed-capacity aligned expert tiles."""
    alignment = FP8_ROW_ALIGNMENT
    rows = expert_indices.numel()
    # A nonempty expert consumes at least one assignment.
    capacity = (_ceil_div(rows, alignment) + min(num_experts, rows) - 1) * alignment if rows else 0
    if capacity > INT32_MAX:
        raise unsupported("routed_swiglu", "FP8 route capacity exceeds the supported int32 extent")
    device = expert_indices.device
    with cuda_device_context(device):
        expert_indices = expert_indices.resolve_neg()
        order, offsets, inverse = _routing_metadata(
            expert_indices, num_experts, return_order=True, compact_indices=True
        )
        assert order is not None and offsets is not None
        ends = offsets[1:]
        if not rows:
            return FP8Route(
                order,
                inverse,
                FP8GroupLayout(
                    num_experts,
                    capacity,
                    alignment,
                    ends,
                    offsets,
                    torch.empty((5, 0), device=device, dtype=torch.int32),
                ),
            )
        group_block = min(_ALIGN_EXPERT_BLOCK, _next_power_of_two(num_experts))
        sizes = torch.empty_like(ends)
        starts = torch.empty_like(offsets)
        kernel._align_groups[(1,)](ends, sizes, starts, num_experts, group_block, alignment, num_warps=4)
        tile_count = capacity // alignment
        tiles = torch.empty((5, tile_count), device=device, dtype=torch.int32)
        kernel._build_tile_table[(_ceil_div(tile_count, 128),)](
            ends,
            starts,
            sizes,
            tiles,
            tile_count,
            num_experts,
            max(1, (num_experts - 1).bit_length()),
            alignment,
            128,
            num_warps=4,
        )
        kernel._align_inverse[(_ceil_div(rows, 512),)](
            expert_indices,
            inverse,
            starts,
            offsets,
            rows,
            expert_indices.shape[1],
            *expert_indices.stride(),
            512,
            num_warps=4,
        )
    return FP8Route(order, inverse, FP8GroupLayout(num_experts, capacity, alignment, sizes, starts, tiles))


_CotangentScales = tuple[Tensor | None, Tensor | None, Tensor]


def _prepare_cotangent_scales(
    upstream: Tensor,
    weights: Tensor,
    route_scale: float,
    dtype: torch.dtype,
    experts: int,
    *,
    adjoint: bool,
    weighted: bool,
) -> _CotangentScales:
    r"""Resolve row and weighted scales over one logical token window."""
    upstream = upstream.resolve_neg()
    weights = weights.resolve_neg() if weighted else weights
    tokens, logical_channels = upstream.shape
    channels = aligned_fp8_channels(logical_channels)
    block_columns = min(_COTANGENT_AMAX_COLUMNS, _next_power_of_two(channels))
    block_rows = max(1, min(16, _COTANGENT_AMAX_COLUMNS // block_columns))
    block_slots = min(_COTANGENT_AMAX_COLUMNS, _next_power_of_two(weights.shape[1]))
    if weighted:
        block_rows = min(block_rows, _COTANGENT_AMAX_COLUMNS // block_slots)
    parts = _ceil_div(tokens, block_rows)
    device = upstream.device
    partials = torch.empty(parts, device=device, dtype=torch.float32) if weighted else None
    raw_scale = torch.empty(tokens, device=device, dtype=torch.float32) if adjoint else None
    kernel._cotangent_amax[(parts,)](
        upstream,
        weights,
        partials,
        raw_scale,
        tokens,
        route_scale,
        weights.shape[1],
        channels,
        logical_channels,
        *upstream.stride(),
        *weights.stride(),
        tl.bfloat16 if dtype == torch.bfloat16 else tl.float16,
        block_rows,
        block_columns,
        block_slots,
        adjoint,
        weighted,
        _E5_MAX,
        _TINY,
        num_warps=4,
        enable_fp_fusion=False,
    )
    if not weighted:
        assert raw_scale is not None
        return None, None, raw_scale
    scale = torch.empty((), device=device, dtype=torch.float32)
    kernel._cotangent_scale[(1,)](
        partials,
        scale,
        parts,
        min(_COTANGENT_SCALE_BLOCK, _next_power_of_two(parts)),
        _E5_MAX,
        _TINY,
        num_warps=8,
    )
    expert_scales = scale.expand(experts)
    return scale, expert_scales, raw_scale if raw_scale is not None else expert_scales


def _pack_routes(
    input: Tensor,
    route: FP8Route,
    *,
    top_k: int,
    dtype: torch.dtype,
    columnwise: bool = False,
    rowwise: bool = True,
    token_encoding: FP8Operand | None = None,
    gradient_weights: Tensor | None = None,
    cotangent_scales: _CotangentScales | None = None,
    route_scale: float = 1.0,
    adjoint: bool = False,
) -> FP8Rows:
    r"""Gather encoded tokens or pack independently scaled routed cotangents."""
    assert rowwise or columnwise
    assert not adjoint or gradient_weights is not None
    layout = route.layout
    channels = aligned_fp8_channels(input.shape[1])
    gradient = gradient_weights is not None
    scale_operand = _routing_scale(route_scale)
    storage_dtype = torch.float8_e5m2 if gradient else torch.float8_e4m3fn
    device = input.device
    size = layout.capacity * channels
    with cuda_device_context(device):
        row = torch.empty(size, device=device, dtype=storage_dtype) if rowwise else None
        column = torch.empty(size, device=device, dtype=storage_dtype) if columnwise else None
        experts = layout.num_experts
        expert_scales: Tensor | None
        if not size:
            expert_scales = torch.ones(experts, device=device, dtype=torch.float32)
            row_scales = torch.ones(input.shape[0], device=device, dtype=torch.float32) if adjoint else expert_scales
        else:
            if gradient_weights is not None:
                values = input.resolve_neg()
                # An adjoint-only row encoding never uses the weighted scale.
                weighted = columnwise or not adjoint
                weights = gradient_weights.resolve_neg() if weighted else gradient_weights
                if cotangent_scales is None:
                    cotangent_scales = _prepare_cotangent_scales(
                        values, weights, scale_operand, dtype, experts, adjoint=adjoint, weighted=weighted
                    )
                scale, expert_scales, row_scales = cotangent_scales
            else:
                encoded = quantize_rows(input, dtype) if token_encoding is None else token_encoding
                values, scale = encoded.values, encoded.scale
                weights = values
                expert_scales = row_scales = scale.expand(experts)
            block_columns = 64 if gradient else 128
            block_rows = 2 * FP8_PRODUCER_ROWS if gradient and columnwise and not rowwise else FP8_PRODUCER_ROWS
            row_blocks = layout.capacity // block_rows
            column_blocks = _ceil_div(channels, block_columns)
            grid = feature_grid(row_blocks, column_blocks)
            kernel._pack_routes[grid](
                values,
                weights,
                route.order,
                layout.tiles,
                scale,
                row_scales,
                row,
                column,
                scale_operand,
                layout.capacity // layout.alignment,
                top_k,
                channels,
                values.shape[1],
                *values.stride(),
                *weights.stride(),
                block_rows,
                block_columns,
                layout.alignment,
                _E5_MAX if gradient else _E4_MAX,
                tl.float8e5 if gradient else tl.float8e4nv,
                tl.bfloat16 if dtype == torch.bfloat16 else tl.float16,
                gradient,
                rowwise,
                columnwise,
                adjoint,
                grid[2] > 1,
                num_warps=4,
                enable_fp_fusion=False,
            )
    return FP8Rows(
        channels,
        dtype,
        row.view(torch.uint8) if row is not None else None,
        column.view(torch.uint8) if column is not None else None,
        row_scales if rowwise else None,
        expert_scales if columnwise else None,
    )
