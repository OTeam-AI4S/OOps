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

import math

import torch
from torch import Tensor

from oops.core._math import _ceil_div
from oops.runtime import (
    CUDA_MAX_GRID_X,
    INT32_MAX,
    cuda_device_caps,
    cuda_device_context,
    empty_contiguous,
    resolve_neg_preserving_broadcast,
)

from .kernel import (
    _finish_carries,
    _gather,
    _initialize,
    _radix_histogram,
    _radix_scan,
    _radix_scatter,
    _scan_tiles,
)
from .layout import _has_contiguous_features
from .profiles import resolve_schedule
from .schedule import IndexedGatherProblem, IndexedReductionProblem

_RADIX_BITS = 8
_RADIX = 1 << _RADIX_BITS
_SCAN_BLOCK_TILES = 512


def _run_gather(values: Tensor, indices: Tensor) -> Tensor:
    indices = resolve_neg_preserving_broadcast(indices)
    shape = tuple(values.shape[1:])
    features, edges = math.prod(shape), indices.shape[0]
    if not features or not edges:
        return empty_contiguous((edges, *shape), device=values.device, dtype=values.dtype)
    output = torch.empty((edges, *shape), device=values.device, dtype=values.dtype)
    strides = tuple(values.stride())
    contiguous_features = _has_contiguous_features(shape, strides)
    target = cuda_device_caps(values.device)
    schedule = resolve_schedule(target)
    problem = IndexedGatherProblem(edges=edges, features=features, dtype=values.dtype)
    plan = schedule.resolve_gather(problem)
    with cuda_device_context(values.device):
        _gather.run(
            values,
            indices,
            output,
            edges,
            features,
            strides[0],
            () if contiguous_features else shape,
            () if contiguous_features else strides,
            indices.stride(0),
            contiguous_features,
            features % plan.block_features == 0,
            plan.index_int32,
            values.is_neg(),
            plan.block_rows,
            plan.block_features,
            grid=plan.grid,
            num_warps=plan.num_warps,
            warmup=False,
        )
    return output


def _sort_indices(indices: Tensor, size: int, log_block: int) -> tuple[Tensor, Tensor]:
    edges = indices.shape[0]
    block_edges = 1 << log_block
    tiles = _ceil_div(edges, block_edges)
    active_bits = max(1, (size - 1).bit_length())
    passes = _ceil_div(active_bits, _RADIX_BITS)

    key_dtype = torch.int32 if size < INT32_MAX else torch.int64
    order_dtype = torch.int32 if edges <= INT32_MAX else torch.int64
    prefix_dtype = torch.int32 if edges <= INT32_MAX else torch.int64

    counts = torch.empty((_RADIX, tiles), device=indices.device, dtype=prefix_dtype)
    totals = torch.empty((_RADIX,), device=indices.device, dtype=prefix_dtype)
    keys_out = torch.empty((edges,), device=indices.device, dtype=key_dtype)
    order_out = torch.empty((edges,), device=indices.device, dtype=order_dtype)
    keys_alt = torch.empty_like(keys_out) if passes > 1 else keys_out
    order_alt = torch.empty_like(order_out) if passes > 1 else order_out

    tile_grid = (min(tiles, CUDA_MAX_GRID_X),)
    scan_grid = (_RADIX,)
    index_stride = indices.stride(0)

    keys_src, order_src = indices, order_out
    keys_dst, order_dst = keys_out, order_out
    for step in range(passes):
        first_pass = step == 0
        shift = step * _RADIX_BITS
        stride = index_stride if first_pass else 1
        _radix_histogram.run(
            keys_src,
            counts,
            edges,
            stride,
            shift,
            first_pass,
            _RADIX,
            block_edges,
            grid=tile_grid,
            num_warps=4,
            warmup=False,
        )
        _radix_scan.run(
            counts,
            totals,
            tiles,
            _SCAN_BLOCK_TILES,
            grid=scan_grid,
            num_warps=4,
            warmup=False,
        )
        _radix_scatter.run(
            keys_src,
            order_src,
            counts,
            totals,
            keys_dst,
            order_dst,
            edges,
            stride,
            shift,
            first_pass,
            log_block,
            _RADIX,
            grid=tile_grid,
            num_warps=4,
            warmup=False,
        )
        keys_src, order_src = keys_dst, order_dst
        keys_dst = keys_alt if keys_src is keys_out else keys_out
        order_dst = order_alt if order_src is order_out else order_out

    return keys_src, order_src


def _run_forward(
    base: Tensor | None,
    indices: Tensor,
    values: Tensor,
    size: int,
    sorted_indices: bool,
) -> Tensor:
    indices = resolve_neg_preserving_broadcast(indices)
    shape = tuple(values.shape[1:])
    features, edges = math.prod(shape), values.shape[0]
    if not features or not size:
        return empty_contiguous((size, *shape), device=values.device, dtype=values.dtype)

    target = cuda_device_caps(values.device)
    schedule = resolve_schedule(target)
    problem = IndexedReductionProblem(
        size=size,
        edges=max(1, edges),
        features=features,
        dtype=values.dtype,
    )
    plan = schedule.resolve(problem)

    with cuda_device_context(values.device):
        output = torch.empty((size, *shape), device=values.device, dtype=values.dtype)
        has_base = base is not None
        base_operand = base if base is not None else output
        contiguous_base = base.is_contiguous() if base is not None else True
        base_strides = tuple(base.stride()) if (base is not None and not contiguous_base) else ()
        contiguous_base_features = True if contiguous_base else _has_contiguous_features(shape, base_strides)
        base_row_stride = base_strides[0] if base_strides else features
        _initialize.run(
            base_operand,
            output,
            size,
            features,
            base_row_stride,
            () if contiguous_base_features else shape,
            () if contiguous_base_features else base_strides,
            contiguous_base,
            contiguous_base_features,
            has_base,
            base.is_neg() if base is not None else False,
            plan.init_block_elements,
            grid=(min(_ceil_div(size * features, plan.init_block_elements), CUDA_MAX_GRID_X),),
            num_warps=plan.init_warps,
            warmup=False,
        )

        if not edges:
            return output

        if sorted_indices:
            keys, order = indices, None
        else:
            keys, order = _sort_indices(indices, size, plan.radix_log_block)

        value_strides = tuple(values.stride())
        contiguous_features = _has_contiguous_features(shape, value_strides)
        tiles = _ceil_div(edges, plan.chunk_edges)
        double = values.dtype == torch.float64
        work_dtype = torch.float64 if double else torch.float32
        carry_key_dtype = torch.int32 if plan.key_int32 else torch.int64
        num_carries = 2 * tiles
        carry_keys = torch.empty((num_carries,), device=keys.device, dtype=carry_key_dtype)
        carry_values = torch.empty((num_carries, features), device=values.device, dtype=work_dtype)

        _scan_tiles.run(
            values,
            keys,
            order if order is not None else indices,
            output,
            carry_keys,
            carry_values,
            features,
            edges,
            tiles,
            value_strides[0],
            keys.stride(0),
            () if contiguous_features else shape,
            () if contiguous_features else value_strides,
            contiguous_features,
            features % plan.block_features == 0,
            plan.key_int32,
            double,
            order is not None,
            has_base,
            values.is_neg(),
            plan.block_edges,
            plan.scan_steps,
            plan.block_features,
            grid=plan.grid,
            num_warps=plan.num_warps,
            warmup=False,
        )
        carry_tiles = _ceil_div(num_carries, plan.carry_block_carries)
        _finish_carries.run(
            carry_keys,
            carry_values,
            output,
            features,
            num_carries,
            carry_tiles,
            features % plan.carry_block_features == 0,
            plan.key_int32,
            double,
            has_base,
            plan.carry_block_carries,
            plan.carry_block_features,
            grid=plan.carry_grid,
            num_warps=plan.carry_warps,
            warmup=False,
        )
        return output
