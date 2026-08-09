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

from math import prod

import torch
import triton
import triton.language as tl
from torch import Tensor

from oops.core.triton import row_offset
from oops.runtime import CUDA_MAX_GRID_X, cuda_device_context, plain_tensor_call


@triton.jit
def _sorted_lower_bound(
    sorted_ptr, key, length, live, search_steps, stride: tl.constexpr = 1, negative: tl.constexpr = False
):
    low = tl.full(key.shape, 0, tl.int64)
    high = tl.full(key.shape, length, tl.int64)
    for _ in range(search_steps):
        active = live & (low < high)
        middle = low + (high - low) // 2
        value = tl.load(sorted_ptr + middle * stride, active, 0)
        if negative:
            value = -value
        right = value.to(tl.int64) < key
        low = tl.where(active & right, middle + 1, low)
        high = tl.where(active & ~right, middle, high)
    return low


@triton.jit(do_not_specialize=["edges", "extent"])
def _sorted_row_boundaries(row, out, edges, extent, stride: tl.constexpr, block: tl.constexpr, negative: tl.constexpr):
    remaining = edges.to(tl.int64)
    search_steps = 0
    while remaining > 0:
        search_steps += 1
        remaining >>= 1
    origin = tl.full((), 0, tl.int64)
    first_row = tl.load(row, edges > 0, 0)
    if negative:
        first_row = -first_row
    if first_row < 0:
        origin = _sorted_lower_bound(row, origin, edges, tl.full((), True, tl.int1), search_steps, stride, negative)
    tiles = extent // block + (extent % block != 0)
    for tile in range(tl.program_id(0).to(tl.int64), tiles, tl.num_programs(0)):
        first = tile * block
        last = first + tl.minimum(block, extent - first) - 1
        endpoint = tl.arange(0, 2)
        keys = tl.where(endpoint == 0, first, last)
        edges_at_bounds = _sorted_lower_bound(
            row, keys, edges, tl.full((2,), True, tl.int1), search_steps, stride, negative
        )
        left = tl.min(edges_at_bounds, axis=0)
        span = tl.max(edges_at_bounds, axis=0) - left
        remaining = span
        local_steps = 0
        while remaining > 0:
            local_steps += 1
            remaining >>= 1
        position = first + tl.arange(0, block)
        active = position < extent
        bound = _sorted_lower_bound(row + left * stride, position, span, active, local_steps, stride, negative)
        tl.store(out + position, bound + left - origin, active)


@triton.jit(do_not_specialize=["edges", "extent", "first_node", "batches"])
def _batched_destination_boundaries(
    sorted_ptr,
    out_ptr,
    edges,
    extent,
    first_node,
    batches,
    batch_shape: tl.constexpr,
    batch_strides: tl.constexpr,
    edge_stride: tl.constexpr,
    block: tl.constexpr,
    negative: tl.constexpr,
):
    edges = tl.cast(edges, tl.int64)
    extent = tl.cast(extent, tl.int64)
    first_node = tl.cast(first_node, tl.int64)
    batches = tl.cast(batches, tl.int64)
    remaining = edges
    search_steps = 0
    while remaining > 0:
        search_steps += 1
        remaining >>= 1
    tiles_per_batch = extent // block + (extent % block != 0)
    total_tiles = batches * tiles_per_batch
    for linear_tile in range(tl.program_id(0).to(tl.int64), total_tiles, tl.num_programs(0)):
        batch = linear_tile // tiles_per_batch
        tile = linear_tile % tiles_per_batch
        row_ptr = sorted_ptr + row_offset(batch, batch_shape, batch_strides)
        local_first = tile * block
        local_last = local_first + tl.minimum(block, extent - local_first) - 1
        endpoint = tl.arange(0, 2)
        keys = first_node + tl.where(endpoint == 0, local_first, local_last)
        edges_at_bounds = _sorted_lower_bound(
            row_ptr, keys, edges, tl.full((2,), True, tl.int1), search_steps, edge_stride, negative
        )
        left = tl.min(edges_at_bounds, axis=0)
        span = tl.max(edges_at_bounds, axis=0) - left
        remaining = span
        local_steps = 0
        while remaining > 0:
            local_steps += 1
            remaining >>= 1
        position = local_first + tl.arange(0, block)
        active = position < extent
        bound = _sorted_lower_bound(
            row_ptr + left * edge_stride,
            first_node + position,
            span,
            active,
            local_steps,
            edge_stride,
            negative,
        )
        tl.store(out_ptr + batch * extent + position, bound + left, active)


def _run(row: Tensor, num_rows: int, dtype: torch.dtype) -> Tensor:
    with cuda_device_context(row.device):
        extent = num_rows + 1
        boundaries = torch.empty((extent,), device=row.device, dtype=dtype)
        _sorted_row_boundaries[(min(triton.cdiv(extent, 256), CUDA_MAX_GRID_X),)](
            row, boundaries, row.numel(), extent, row.stride(0), 256, row.is_neg(), num_warps=4
        )
        return boundaries


@torch.library.custom_op("oops::_csr_sorted_row_boundaries", mutates_args=(), device_types="cuda")
def _boundaries(row: Tensor, num_rows: int, dtype: torch.dtype) -> Tensor:
    return _run(row, num_rows, dtype)


@_boundaries.register_fake
def _boundaries_fake(row, num_rows, dtype):
    return row.new_empty((num_rows + 1,), dtype=dtype)


def _launch_sorted_row_boundaries(row: Tensor, num_rows: int, dtype: torch.dtype) -> Tensor:
    operation = _run if plain_tensor_call(row) else _boundaries
    return operation(row, num_rows, dtype)


def _run_destination_boundaries(sorted_destinations: Tensor, first_node: int, num_nodes: int) -> Tensor:
    extent = num_nodes + 1
    out_shape = (*sorted_destinations.shape[:-1], extent)
    batches = prod(sorted_destinations.shape[:-1])
    boundaries = torch.empty(out_shape, device=sorted_destinations.device, dtype=torch.long)
    if batches == 0 or extent == 0:
        return boundaries
    edges = sorted_destinations.shape[-1]
    tiles = batches * triton.cdiv(extent, 256)
    with cuda_device_context(sorted_destinations.device):
        _batched_destination_boundaries[(min(tiles, CUDA_MAX_GRID_X),)](
            sorted_destinations,
            boundaries,
            edges,
            extent,
            first_node,
            batches,
            tuple(sorted_destinations.shape[:-1]),
            tuple(sorted_destinations.stride()[:-1]),
            sorted_destinations.stride(-1),
            256,
            sorted_destinations.is_neg(),
            num_warps=4,
        )
    return boundaries


@torch.library.custom_op("oops::_csr_destination_boundaries", mutates_args=(), device_types="cuda")
def _destination_boundaries_op(sorted_destinations: Tensor, first_node: int, num_nodes: int) -> Tensor:
    return _run_destination_boundaries(sorted_destinations, first_node, num_nodes)


@_destination_boundaries_op.register_fake
def _destination_boundaries_fake(sorted_destinations: Tensor, first_node: int, num_nodes: int) -> Tensor:
    del first_node
    return torch.empty(
        (*sorted_destinations.shape[:-1], num_nodes + 1),
        device=sorted_destinations.device,
        dtype=torch.long,
    )


def _launch_destination_boundaries(sorted_destinations: Tensor, first_node: int, num_nodes: int) -> Tensor:
    operation = _run_destination_boundaries if plain_tensor_call(sorted_destinations) else _destination_boundaries_op
    return operation(sorted_destinations, first_node, num_nodes)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
_NEGATIVE_DISPATCH.impl("_csr_sorted_row_boundaries", torch.library.fallthrough_kernel)
_NEGATIVE_DISPATCH.impl("_csr_destination_boundaries", torch.library.fallthrough_kernel)
