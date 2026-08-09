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
from torch import Tensor

from oops.core._math import _ceil_div
from oops.runtime import (
    CUDA_MAX_GRID_X,
    STANDARD_FLOAT_DTYPES,
    cuda_device_caps,
    cuda_device_context,
    empty_contiguous,
    tensors_share_device,
)

from . import kernel
from .indexing import csr_feature_layout
from .schedule import resolve_sum_scan_plan

_SUPPORTED_DTYPES = (*STANDARD_FLOAT_DTYPES, torch.float64)


def _supports_reduction_layout(values: Tensor, row_offsets: Tensor) -> bool:
    return (
        values.is_cuda
        and row_offsets.is_cuda
        and tensors_share_device(values, row_offsets)
        and values.is_floating_point()
        and values.dtype in _SUPPORTED_DTYPES
        and row_offsets.dtype in (torch.int32, torch.int64)
        and values.dim() >= 1
        and values.layout is torch.strided
        and row_offsets.dim() == 1
        and row_offsets.layout is torch.strided
    )


def _rows_per_edge(per_segment: Tensor, segment_ids: Tensor, inferred_segments: int) -> Tensor:
    r"""Uncovered edges and trailing empty segments contribute zero."""

    covered = per_segment.narrow(0, 0, inferred_segments)
    padded = torch.cat((covered, covered.new_zeros((1, *covered.shape[1:]))))
    return padded.index_select(0, segment_ids)


def _flat_features(values: Tensor) -> int:
    features = 1
    for dim in values.shape[1:]:
        features *= dim
    return features


def _sum_csr(
    values: Tensor, row_offsets: Tensor, out_segments: int, inferred_segments: int, segment_ids: Tensor | None = None
) -> Tensor:
    return _run_sum_csr(values, row_offsets, out_segments, inferred_segments, None, None, 0, segment_ids=segment_ids)


def _sum_csr_ordered_products(
    values: Tensor,
    coefficients: Tensor,
    edge_order: Tensor,
    row_offsets: Tensor,
    rows: int,
    channels: int,
) -> Tensor:
    # Each coefficient multiplies a contiguous channel group in its edge row.
    return _run_sum_csr(values, row_offsets, rows, rows, edge_order, coefficients, channels)


def _run_sum_csr(
    values: Tensor,
    row_offsets: Tensor,
    out_segments: int,
    inferred_segments: int,
    edge_order: Tensor | None,
    coefficients: Tensor | None,
    coefficient_channels: int,
    *,
    segment_ids: Tensor | None = None,
) -> Tensor:
    ids = segment_ids if segment_ids is not None and segment_ids.layout is torch.strided else None
    features = _flat_features(values)
    shape = (out_segments, *values.shape[1:])
    if features == 0 or out_segments == 0:
        return empty_contiguous(shape, device=values.device, dtype=values.dtype)
    if values.shape[0] == 0:
        return torch.zeros(shape, device=values.device, dtype=values.dtype)
    value_layout = csr_feature_layout(values)
    coefficient_layout = csr_feature_layout(coefficients) if coefficients is not None else None
    dtype = torch.float64 if values.dtype == torch.float64 else torch.float32
    target = cuda_device_caps(values.device)
    plan = resolve_sum_scan_plan(
        values.shape[0],
        features,
        8 if dtype == torch.float64 else 4,
        target.resources.multiprocessor_count,
        target=target,
    )
    merge_rows = plan.merge_rows
    if out_segments > CUDA_MAX_GRID_X:
        # Pack empty rows for vectorized writes when the physical grid would overflow.
        merge_rows = max(merge_rows, 1024 // plan.block_features)
    row_tiles = _ceil_div(out_segments, merge_rows)
    with cuda_device_context(values.device):
        row_offsets = row_offsets.contiguous()
        out = torch.empty((out_segments, *values.shape[1:]), device=values.device, dtype=values.dtype)
        partial = torch.empty((plan.wave_chunks * 2, plan.wave_features), device=values.device, dtype=dtype)
        carry = torch.empty((2, plan.wave_features), device=values.device, dtype=dtype)
        for feature_base in range(0, features, plan.wave_features):
            feature_grid = (
                min(plan.wave_features, features - feature_base) + plan.block_features - 1
            ) // plan.block_features
            for wave, chunk_base in enumerate(range(0, plan.chunks, plan.wave_chunks)):
                current_chunks = min(plan.wave_chunks, plan.chunks - chunk_base)
                kernel._sum_scan_chunks.run(
                    values,
                    row_offsets,
                    partial,
                    out,
                    values.shape[0],
                    inferred_segments,
                    features,
                    feature_base,
                    chunk_base,
                    plan.wave_features,
                    values.dtype == torch.float64,
                    row_offsets.is_neg(),
                    inferred_segments.bit_length(),
                    plan.block_edges,
                    plan.block_features,
                    feature_grid,
                    row_offsets if edge_order is None else edge_order,
                    values if coefficients is None else coefficients,
                    coefficient_channels,
                    value_layout,
                    coefficient_layout,
                    ids,
                    1 if ids is None else ids.stride(0),
                    ids is not None and ids.is_neg(),
                    grid=(current_chunks * feature_grid,),
                    warmup=False,
                    num_warps=plan.num_warps,
                    enable_fp_fusion=edge_order is None,
                )
                for row_tile_base in range(0, row_tiles, CUDA_MAX_GRID_X):
                    kernel._sum_scan_merge.run(
                        row_offsets,
                        partial,
                        carry,
                        out,
                        values.shape[0],
                        inferred_segments,
                        out_segments,
                        features,
                        feature_base,
                        plan.wave_features,
                        chunk_base,
                        current_chunks,
                        wave % 2,
                        row_tile_base or None,
                        values.dtype == torch.float64,
                        row_offsets.is_neg(),
                        plan.block_edges,
                        plan.block_features,
                        32,
                        merge_rows,
                        grid=(min(row_tiles - row_tile_base, CUDA_MAX_GRID_X), feature_grid),
                        warmup=False,
                        num_warps=4,
                    )
        return out


def _sum_backward_csr(
    grad_out: Tensor, row_offsets: Tensor, num_edges: int, inferred_segments: int, segment_ids: Tensor | None = None
) -> Tensor:
    ids = segment_ids if segment_ids is not None and segment_ids.layout is torch.strided else None
    shape = (num_edges, *grad_out.shape[1:])
    features = _flat_features(grad_out)
    if num_edges == 0 or features == 0:
        return empty_contiguous(shape, device=grad_out.device, dtype=grad_out.dtype)
    if inferred_segments == 0:
        return torch.zeros(shape, device=grad_out.device, dtype=grad_out.dtype)
    plan = resolve_sum_scan_plan(
        num_edges,
        features,
        8 if grad_out.dtype == torch.float64 else 4,
        cuda_device_caps(grad_out.device).resources.multiprocessor_count,
    )
    with cuda_device_context(grad_out.device):
        result = torch.empty(shape, device=grad_out.device, dtype=grad_out.dtype)
        for feature_base in range(0, features, plan.wave_features):
            feature_grid = (
                min(plan.wave_features, features - feature_base) + plan.block_features - 1
            ) // plan.block_features
            for chunk_base in range(0, plan.chunks, plan.wave_chunks):
                kernel._sum_gather_backward.run(
                    grad_out,
                    row_offsets,
                    result,
                    num_edges,
                    inferred_segments,
                    features,
                    feature_base,
                    chunk_base,
                    grad_out.stride(0),
                    tuple(grad_out.shape[1:]),
                    tuple(grad_out.stride()[1:]),
                    grad_out.is_neg(),
                    row_offsets.is_neg(),
                    row_offsets.stride(0),
                    inferred_segments.bit_length(),
                    plan.block_edges,
                    plan.block_features,
                    feature_grid,
                    ids,
                    1 if ids is None else ids.stride(0),
                    ids is not None and ids.is_neg(),
                    grid=(min(plan.wave_chunks, plan.chunks - chunk_base) * feature_grid,),
                    warmup=False,
                    num_warps=4,
                )
        return result
