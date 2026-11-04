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
from torch.library import triton_op, wrap_triton

from oops.runtime import CUDA_MAX_GRID_X, cuda_device_context, plain_tensor_call

from .boundaries import _sorted_lower_bound
from .indexing import load_row_offset, row_for_edge


@triton.jit
def _compute_edge_row_ids(
    offsets_ptr,
    output_ptr,
    num_edges,
    num_rows,
    offset_stride: tl.constexpr,
    offsets_negative: tl.constexpr,
    block_edges: tl.constexpr,
    require_endpoint_coverage: tl.constexpr,
    segment_ids=None,
    id_stride: tl.constexpr = 1,
    ids_negative: tl.constexpr = False,
):
    search_steps = tl.full((), 0, tl.int32)
    remaining = tl.cast(num_rows, tl.int64)
    if segment_ids is None:
        while remaining > 0:
            search_steps += 1
            remaining >>= 1
    if require_endpoint_coverage:
        first = load_row_offset(offsets_ptr, 0, True, num_edges, offsets_negative, offset_stride)
        terminal = load_row_offset(
            offsets_ptr, tl.cast(num_rows, tl.int64), True, num_edges, offsets_negative, offset_stride
        )
    tile = tl.program_id(0).to(tl.int64)
    tiles = tl.cast(num_edges, tl.int64) // block_edges + (num_edges % block_edges != 0)
    while tile < tiles:
        base = tile * block_edges
        lane = tl.arange(0, block_edges)
        live = lane < num_edges - base
        edge = base + tl.where(live, lane, 0)
        if segment_ids is None:
            row, _, _, covered = row_for_edge(
                offsets_ptr,
                edge,
                num_rows,
                num_edges,
                offsets_negative,
                offset_stride,
                search_steps,
                tl.int64,
            )
        else:
            row = tl.load(segment_ids + edge * id_stride, live, 0).to(tl.int64)
            if ids_negative:
                row = -row
            covered = live
        if require_endpoint_coverage:
            covered &= (edge >= first) & (edge < terminal)
        tl.store(output_ptr + edge, tl.where(covered, row, num_rows), live)
        tile += tl.num_programs(0)


@triton_op("oops::_csr_edge_row_ids", mutates_args=())
def _edge_row_ids(
    row_offsets: Tensor,
    num_edges: int,
    dtype: torch.dtype = torch.int64,
    require_endpoint_coverage: bool = False,
    segment_ids: Tensor | None = None,
) -> Tensor:
    result = torch.empty((num_edges,), device=row_offsets.device, dtype=dtype)
    grid = (torch.sym_min((num_edges + 255) // 256, CUDA_MAX_GRID_X),)
    wrap_triton(_compute_edge_row_ids)[grid](
        row_offsets,
        result,
        num_edges,
        row_offsets.numel() - 1,
        row_offsets.stride(0),
        row_offsets.is_neg(),
        256,
        require_endpoint_coverage,
        segment_ids,
        1 if segment_ids is None else segment_ids.stride(0),
        segment_ids is not None and segment_ids.is_neg(),
        num_warps=4,
    )
    return result


def edge_row_ids(
    row_offsets: Tensor,
    num_edges: int,
    *,
    dtype: torch.dtype = torch.int64,
    require_endpoint_coverage: bool = False,
    segment_ids: Tensor | None = None,
) -> Tensor:
    r"""Return edge-to-row metadata for CSR boundaries. Uncovered edges use the row count."""
    if not plain_tensor_call(row_offsets, segment_ids):
        return _edge_row_ids(row_offsets, num_edges, dtype, require_endpoint_coverage, segment_ids)
    with cuda_device_context(row_offsets.device):
        result = torch.empty((num_edges,), device=row_offsets.device, dtype=dtype)
        if num_edges:
            _compute_edge_row_ids.run(
                row_offsets,
                result,
                num_edges,
                row_offsets.numel() - 1,
                row_offsets.stride(0),
                row_offsets.is_neg(),
                256,
                require_endpoint_coverage,
                segment_ids,
                1 if segment_ids is None else segment_ids.stride(0),
                segment_ids is not None and segment_ids.is_neg(),
                grid=(min((num_edges + 255) // 256, CUDA_MAX_GRID_X),),
                warmup=False,
                num_warps=4,
            )
        return result


@triton.jit
def _compute_ordered_edge_metadata(
    offsets_ptr,
    sorted_ptr,
    sources_ptr,
    boundaries_ptr,
    num_edges,
    num_rows,
    num_nodes,
    offset_stride: tl.constexpr,
    offsets_negative: tl.constexpr,
    need_sources: tl.constexpr,
    block_edges: tl.constexpr,
):
    row_steps = tl.full((), 0, tl.int32)
    remaining = tl.cast(num_rows, tl.int64)
    if need_sources:
        while remaining > 0:
            row_steps += 1
            remaining >>= 1
    edge_steps = tl.full((), 0, tl.int32)
    remaining = tl.cast(num_edges, tl.int64)
    while remaining > 0:
        edge_steps += 1
        remaining >>= 1
    limit = tl.cast(num_nodes, tl.int64) + 1
    if need_sources:
        limit = tl.maximum(limit, num_edges)
    tiles = limit // block_edges + (limit % block_edges != 0)
    tile = tl.program_id(0).to(tl.int64)
    while tile < tiles:
        base = tile * block_edges
        lane = tl.arange(0, block_edges)
        live = lane < limit - base
        item = base + tl.where(live, lane, 0)
        if need_sources and base < num_edges:
            row, _, _, covered = row_for_edge(
                offsets_ptr, item, num_rows, num_edges, offsets_negative, offset_stride, row_steps, tl.int64
            )
            tl.store(sources_ptr + item, tl.where(covered, row, num_rows), live & (item < num_edges))
        if base <= num_nodes:
            boundary = _sorted_lower_bound(sorted_ptr, item, num_edges, live & (item <= num_nodes), edge_steps)
            tl.store(boundaries_ptr + item, boundary, live & (item <= num_nodes))
        tile += tl.num_programs(0)


@triton_op("oops::_csr_ordered_edge_metadata", mutates_args=())
def _ordered_edge_metadata(
    row_offsets: Tensor,
    sorted_columns: Tensor,
    num_nodes: int,
    need_sources: bool,
) -> tuple[Tensor, Tensor]:
    edges = sorted_columns.numel()
    sources = torch.empty((edges if need_sources else 0,), device=row_offsets.device, dtype=torch.int64)
    boundaries = torch.empty((num_nodes + 1,), device=row_offsets.device, dtype=torch.int64)
    limit = torch.sym_max(edges, num_nodes + 1) if need_sources else num_nodes + 1
    grid = (torch.sym_min((limit + 255) // 256, CUDA_MAX_GRID_X),)
    wrap_triton(_compute_ordered_edge_metadata)[grid](
        row_offsets,
        sorted_columns,
        sources,
        boundaries,
        edges,
        row_offsets.numel() - 1,
        num_nodes,
        row_offsets.stride(0),
        row_offsets.is_neg(),
        need_sources,
        256,
        num_warps=4,
    )
    return sources, boundaries


def ordered_edge_metadata(
    row_offsets: Tensor,
    sorted_columns: Tensor,
    num_nodes: int,
    *,
    need_sources: bool,
) -> tuple[Tensor | None, Tensor]:
    r"""Prepare edge rows and node boundaries from contiguous sorted columns."""
    if not plain_tensor_call(row_offsets, sorted_columns):
        sources, boundaries = _ordered_edge_metadata(row_offsets, sorted_columns, num_nodes, need_sources)
        return (sources if need_sources else None), boundaries
    with cuda_device_context(row_offsets.device):
        edges = sorted_columns.numel()
        sources = torch.empty((edges,), device=row_offsets.device, dtype=torch.int64) if need_sources else None
        boundaries = torch.empty((num_nodes + 1,), device=row_offsets.device, dtype=torch.int64)
        limit = max(edges, num_nodes + 1) if need_sources else num_nodes + 1
        _compute_ordered_edge_metadata.run(
            row_offsets,
            sorted_columns,
            row_offsets if sources is None else sources,
            boundaries,
            edges,
            row_offsets.numel() - 1,
            num_nodes,
            row_offsets.stride(0),
            row_offsets.is_neg(),
            need_sources,
            256,
            grid=(min((limit + 255) // 256, CUDA_MAX_GRID_X),),
            warmup=False,
            num_warps=4,
        )
        return sources, boundaries


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
_NEGATIVE_DISPATCH.impl("_csr_edge_row_ids", torch.library.fallthrough_kernel)
_NEGATIVE_DISPATCH.impl("_csr_ordered_edge_metadata", torch.library.fallthrough_kernel)
