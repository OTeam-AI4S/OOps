# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from oops.core.math import ceil_div, next_power_of_two
from oops.runtime import CUDA_MAX_GRID_X

BASE_BLOCK_FEATURES = 64
_FRAGMENT_WORKSPACE_BYTES = 16 << 20
_MERGE_TILE_BYTES = 4096
_BLOCKS_PER_FRAGMENT = 16
_MAX_PRIMARY_ROWS = 4
DESCRIPTOR_BYTES = 3 * 8


@dataclass(frozen=True, slots=True)
class ReductionConfig:
    tile_bytes: int = 2048
    waves: int = 2
    max_block_features: int = BASE_BLOCK_FEATURES
    contiguous_half_features: int | None = None
    short_row_edges: int = 32
    edges_per_warp: int | None = None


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


@lru_cache(maxsize=1024)
def reduction_plan(
    edges: int,
    rows: int,
    features: int,
    itemsize: int,
    multiprocessors: int,
    config: ReductionConfig,
    count_bytes: int = 0,
    *,
    contiguous_half: bool = False,
) -> FragmentPlan:
    row_edge_tile = next_power_of_two(ceil_div(edges, rows))
    # Wide loads amortize offset lookups on short rows. Retain enough
    # independent edge lanes to keep long row reductions parallel.
    width = config.max_block_features
    if contiguous_half and config.contiguous_half_features is not None:
        width = config.contiguous_half_features
    feature_limit = min(width * 4 // itemsize, 8 * config.tile_bytes // (itemsize * row_edge_tile))
    block_features = min(max(BASE_BLOCK_FEATURES, feature_limit), next_power_of_two(features))
    feature_tiles = ceil_div(features, block_features)
    feature_bytes = itemsize * block_features
    edge_limit = min(32, max(config.short_row_edges, row_edge_tile // 4))
    block_edges = min(edge_limit, max(1, config.tile_bytes // feature_bytes), row_edge_tile)
    limit = 1024 if rows > CUDA_MAX_GRID_X else _MAX_PRIMARY_ROWS
    # Pack short rows by their expected extent. A long primary should
    # carry the same work as a single continuation.
    pack_rows = min(limit, max(1, config.tile_bytes // (row_edge_tile * feature_bytes)))
    groups = ceil_div(rows, pack_rows)
    num_warps = min(4, max(1, pack_rows * block_edges * block_features // 32))
    if contiguous_half and config.edges_per_warp is not None:
        num_warps = min(num_warps, max(2, row_edge_tile // config.edges_per_warp))
    # Two statistics and one descriptor per boundary.
    bytes_per_boundary = 2 * features * (itemsize + count_bytes) + DESCRIPTOR_BYTES
    capacity = min(
        max(0, CUDA_MAX_GRID_X - groups),
        _FRAGMENT_WORKSPACE_BYTES // bytes_per_boundary,
        max(1, config.waves * multiprocessors // feature_tiles),
    )
    tile_edges = block_edges * max(_BLOCKS_PER_FRAGMENT, ceil_div(edges, (capacity + 1) * block_edges))
    # A continuation owns at least a complete fragment. If a single
    # partial vector would exceed the budget, its primary covers the row.
    boundaries = min(capacity, max(0, edges // tile_edges - 1))
    merge_elements = max(1, _MERGE_TILE_BYTES // (pack_rows * block_features * (itemsize + count_bytes)))
    block_parts = min(next_power_of_two(boundaries + 1), 1 << (merge_elements.bit_length() - 1))
    return FragmentPlan(
        block_features, feature_tiles, tile_edges, boundaries, groups, pack_rows, block_edges, block_parts, num_warps
    )
