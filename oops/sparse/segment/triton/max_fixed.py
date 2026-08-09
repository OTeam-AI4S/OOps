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
from functools import lru_cache

import torch
from torch import Tensor

from oops.core._math import _ceil_div, _next_power_of_two
from oops.runtime import CUDA_MAX_GRID_X, INT32_MAX, unsupported
from oops.runtime.cuda import MAX_FEATURE_TILES, feature_grid

from ...csr.triton.backend import flat_features
from ...csr.triton.indexing import csr_feature_layout
from . import max_fragments

MAX_BLOCK_FEATURES = 64
_FRAGMENT_WORKSPACE_BYTES = 16 << 20
_MERGE_TILE_BYTES = 4096
_BLOCKS_PER_FRAGMENT = 16
_MAX_PRIMARY_ROWS = 4
_DESCRIPTOR_BYTES = 3 * 8


@dataclass(frozen=True, slots=True)
class MaxFragmentConfig:
    tile_bytes: int = 2048
    waves: int = 2


@dataclass(frozen=True, slots=True)
class FragmentPlan:
    block_features: int
    feature_tiles: int
    tile_edges: int
    boundaries: int
    primary_groups: int
    pack_rows: int
    block_edges: int
    block_parts: int
    num_warps: int


def _saved_count_dtype(dtype: torch.dtype) -> torch.dtype:
    # Backward divides in this dtype after rounding each integer tie count.
    return torch.float64 if dtype == torch.float64 else torch.float32


def _count_dtype(edges: int) -> torch.dtype:
    return torch.int32 if edges <= INT32_MAX else torch.int64


def _launch_forward(
    values: Tensor,
    row_offsets: Tensor,
    out_rows: int,
    rows: int,
    multiprocessors: int,
    config: MaxFragmentConfig,
    *,
    save_counts: bool = False,
) -> tuple[Tensor, Tensor | None]:
    edges = values.shape[0]
    features = flat_features(values)
    use_float64 = values.dtype == torch.float64
    accumulation_dtype = torch.float64 if use_float64 else torch.float32
    dtype = _count_dtype(edges) if save_counts else None
    counts = (
        torch.empty((min(rows, edges), *values.shape[1:]), device=values.device, dtype=_saved_count_dtype(values.dtype))
        if save_counts
        else None
    )
    count_bytes = dtype.itemsize if dtype is not None else 0
    fragments = _fragment_plan(
        edges, out_rows, features, accumulation_dtype.itemsize, multiprocessors, config, count_bytes
    )
    output = torch.empty((out_rows, *values.shape[1:]), device=values.device, dtype=values.dtype)
    boundaries = fragments.boundaries
    partials = _partials(values, features, boundaries, accumulation_dtype, count_bytes)
    groups = fragments.primary_groups + boundaries
    programs = min(groups, CUDA_MAX_GRID_X)
    max_fragments._fragment_forward[feature_grid(programs, fragments.feature_tiles)](
        values,
        row_offsets,
        output,
        counts,
        partials,
        edges,
        rows,
        out_rows,
        features,
        boundaries,
        fragments.primary_groups,
        fragments.tile_edges,
        rows.bit_length(),
        fragments.pack_rows,
        fragments.block_edges,
        fragments.block_features,
        use_float64,
        dtype == torch.int64,
        csr_feature_layout(values),
        grid_stride=programs < groups,
        inspect_empty_tiles=out_rows > CUDA_MAX_GRID_X,
        counts_by_start=edges < rows,
        num_warps=fragments.num_warps,
    )
    max_fragments._fragment_forward_merge[feature_grid(boundaries, fragments.feature_tiles)](
        output,
        counts,
        partials,
        features,
        boundaries,
        fragments.tile_edges,
        fragments.block_features,
        fragments.block_parts,
        use_float64,
        dtype == torch.int64,
        counts_by_start=edges < rows,
        num_warps=fragments.num_warps,
    )
    return output, counts


def _launch_backward(
    values: Tensor,
    row_offsets: Tensor,
    maxima: Tensor,
    upstream: Tensor,
    output: Tensor,
    rows: int,
    multiprocessors: int,
    config: MaxFragmentConfig,
    counts: Tensor,
) -> None:
    edges = values.shape[0]
    features = flat_features(values)
    use_float64 = values.dtype == torch.float64
    accumulation_dtype = torch.float64 if use_float64 else torch.float32
    fragments = _fragment_plan(
        edges, rows, features, accumulation_dtype.itemsize, multiprocessors, config, _count_dtype(edges).itemsize
    )
    groups = fragments.primary_groups + fragments.boundaries
    group_tile = max(1, 4096 // fragments.pack_rows) if rows > CUDA_MAX_GRID_X else 1
    tiles = _ceil_div(groups, group_tile)
    programs = min(tiles, CUDA_MAX_GRID_X)
    max_fragments._fragment_backward[feature_grid(programs, fragments.feature_tiles)](
        values,
        row_offsets,
        maxima,
        upstream,
        output,
        counts,
        edges,
        rows,
        features,
        fragments.boundaries,
        fragments.primary_groups,
        fragments.tile_edges,
        rows.bit_length(),
        fragments.pack_rows,
        fragments.block_edges,
        fragments.block_features,
        use_float64,
        csr_feature_layout(values),
        csr_feature_layout(upstream),
        grid_stride=programs < tiles,
        group_tile=group_tile,
        counts_by_start=edges < rows,
        num_warps=fragments.num_warps,
        enable_fp_fusion=False,
    )


@lru_cache(maxsize=1024)
def _fragment_plan(
    edges: int,
    rows: int,
    features: int,
    itemsize: int,
    multiprocessors: int,
    config: MaxFragmentConfig,
    count_bytes: int = 0,
) -> FragmentPlan:
    block_features = min(MAX_BLOCK_FEATURES, _next_power_of_two(features))
    feature_tiles = _ceil_div(features, block_features)
    if feature_tiles > MAX_FEATURE_TILES:
        raise unsupported("segment_max_csr", "feature grid exceeds CUDA launch limits")
    feature_bytes = itemsize * block_features
    row_edge_tile = _next_power_of_two(_ceil_div(edges, rows))
    block_edges = min(32, max(1, config.tile_bytes // feature_bytes), row_edge_tile)
    limit = 1024 if rows > CUDA_MAX_GRID_X else _MAX_PRIMARY_ROWS
    pack_rows = min(limit, max(1, config.tile_bytes // (block_edges * feature_bytes)))
    groups = _ceil_div(rows, pack_rows)
    num_warps = min(4, max(1, pack_rows * block_edges * block_features // 32))
    # Two statistics and one descriptor per boundary.
    bytes_per_boundary = 2 * features * (itemsize + count_bytes) + _DESCRIPTOR_BYTES
    capacity = min(
        max(0, CUDA_MAX_GRID_X - groups),
        _FRAGMENT_WORKSPACE_BYTES // bytes_per_boundary,
        max(1, config.waves * multiprocessors // feature_tiles),
    )
    tile_edges = block_edges * max(_BLOCKS_PER_FRAGMENT, _ceil_div(edges, (capacity + 1) * block_edges))
    # Every continuation owns at least a complete fragment. Keep at least one
    # boundary slot so the 2-stage pipeline topology is invariant to edge count.
    boundaries = max(1, edges // tile_edges - 1)
    merge_elements = max(1, _MERGE_TILE_BYTES // (pack_rows * block_features * (itemsize + count_bytes)))
    block_parts = min(_next_power_of_two(boundaries + 1), 1 << (merge_elements.bit_length() - 1))
    return FragmentPlan(
        block_features, feature_tiles, tile_edges, boundaries, groups, pack_rows, block_edges, block_parts, num_warps
    )


def _partials(
    values: Tensor, features: int, boundaries: int, accumulation_dtype: torch.dtype, count_bytes: int = 0
) -> Tensor:
    # Statistics start at offset zero. The following descriptor region is
    # naturally 8-byte aligned because each bucket stores two partials.
    bytes_per_boundary = 2 * features * (accumulation_dtype.itemsize + count_bytes) + _DESCRIPTOR_BYTES
    elements = boundaries * (bytes_per_boundary // accumulation_dtype.itemsize)
    return torch.empty(elements, device=values.device, dtype=accumulation_dtype)
