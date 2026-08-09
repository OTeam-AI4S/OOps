# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
from torch import Tensor

from oops.core.math import ceil_div
from oops.runtime import CUDA_MAX_GRID_X, INT32_MAX
from oops.runtime.cuda import MAX_FEATURE_TILES, feature_grid

from ...csr.triton.backend import flat_features
from ...csr.triton.indexing import csr_feature_layout
from ...csr.triton.schedule import DESCRIPTOR_BYTES, ReductionConfig, reduction_plan
from . import reduction_fragments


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
    config: ReductionConfig,
    *,
    save_counts: bool = False,
    sum_values: bool = False,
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
    fragments = reduction_plan(
        edges,
        out_rows,
        features,
        accumulation_dtype.itemsize,
        multiprocessors,
        config,
        count_bytes,
        contiguous_half=values.is_contiguous() and values.element_size() == 2,
    )
    output = torch.empty((out_rows, *values.shape[1:]), device=values.device, dtype=values.dtype)
    boundaries = fragments.boundaries
    partials = _partials(values, features, boundaries, accumulation_dtype, count_bytes) if boundaries else output
    groups = fragments.primary_groups + boundaries
    programs = min(groups, CUDA_MAX_GRID_X)
    for first_tile in range(0, fragments.feature_tiles, MAX_FEATURE_TILES):
        tiles_in_page = min(MAX_FEATURE_TILES, fragments.feature_tiles - first_tile)
        reduction_fragments._fragment_forward[feature_grid(programs, tiles_in_page)](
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
            offset_stride=row_offsets.stride(0),
            offsets_negative=row_offsets.is_neg(),
            first_tile=first_tile,
            grid_stride=programs < groups,
            inspect_empty_tiles=out_rows > CUDA_MAX_GRID_X,
            counts_by_start=edges < rows,
            sum_values=sum_values,
            num_warps=fragments.num_warps,
        )
    if boundaries:
        # The partial workspace bounds the feature grid to one page.
        reduction_fragments._fragment_forward_merge[feature_grid(boundaries, fragments.feature_tiles)](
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
            sum_values=sum_values,
            num_warps=fragments.num_warps,
        )
    return output, counts


def _launch_backward(
    values: Tensor | None,
    row_offsets: Tensor,
    maxima: Tensor | None,
    upstream: Tensor,
    output: Tensor,
    rows: int,
    multiprocessors: int,
    config: ReductionConfig,
    counts: Tensor | None,
) -> None:
    edges = output.shape[0]
    features = flat_features(output)
    use_float64 = output.dtype == torch.float64
    accumulation_dtype = torch.float64 if use_float64 else torch.float32
    fragments = reduction_plan(
        edges,
        rows,
        features,
        accumulation_dtype.itemsize,
        multiprocessors,
        config,
        0 if counts is None else _count_dtype(edges).itemsize,
        contiguous_half=output.element_size() == 2 and (values is None or values.is_contiguous()),
    )
    groups = fragments.primary_groups + fragments.boundaries
    group_tile = max(1, 4096 // fragments.pack_rows) if rows > CUDA_MAX_GRID_X else 1
    tiles = ceil_div(groups, group_tile)
    programs = min(tiles, CUDA_MAX_GRID_X)
    for first_tile in range(0, fragments.feature_tiles, MAX_FEATURE_TILES):
        tiles_in_page = min(MAX_FEATURE_TILES, fragments.feature_tiles - first_tile)
        reduction_fragments._fragment_backward[feature_grid(programs, tiles_in_page)](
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
            None if values is None else csr_feature_layout(values),
            csr_feature_layout(upstream),
            offset_stride=row_offsets.stride(0),
            offsets_negative=row_offsets.is_neg(),
            first_tile=first_tile,
            grid_stride=programs < tiles,
            group_tile=group_tile,
            counts_by_start=edges < rows,
            num_warps=fragments.num_warps,
            enable_fp_fusion=False,
        )


def _partials(
    values: Tensor, features: int, boundaries: int, accumulation_dtype: torch.dtype, count_bytes: int = 0
) -> Tensor:
    # Statistics start at offset zero. The following descriptor region is
    # naturally 8-byte aligned because each bucket stores two partials.
    bytes_per_boundary = 2 * features * (accumulation_dtype.itemsize + count_bytes) + DESCRIPTOR_BYTES
    elements = boundaries * (bytes_per_boundary // accumulation_dtype.itemsize)
    return torch.empty(elements, device=values.device, dtype=accumulation_dtype)
