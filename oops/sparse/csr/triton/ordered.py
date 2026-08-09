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

from oops.core.triton import keyed_scan_add
from oops.runtime import CUDA_MAX_GRID_X, cuda_device_caps, cuda_device_context

from .generic import _flat_features
from .indexing import csr_feature_layout
from .kernel import _sum_scan_load
from .schedule import resolve_sum_scan_plan


@triton.jit
def _ordered_product_chunks(
    values_ptr,
    coefficient_ptr,
    valid_rows_ptr,
    order_ptr,
    destinations_ptr,
    partial_rows_ptr,
    partial_ptr,
    output_ptr,
    edges,
    nodes,
    features,
    feature_base,
    wave_features,
    chunk_base,
    wave_chunks,
    search_steps: tl.constexpr,
    channels: tl.constexpr,
    value_layout: tl.constexpr,
    coefficient_layout: tl.constexpr,
    valid_row_stride: tl.constexpr,
    use_float64: tl.constexpr,
    block_edges: tl.constexpr,
    block_features: tl.constexpr,
    feature_tiles: tl.constexpr,
    wide_rows: tl.constexpr,
):
    program = tl.program_id(0)
    local_chunk = (program // feature_tiles).to(tl.int64)
    feature_tile = (program % feature_tiles).to(tl.int64)
    chunk = chunk_base + local_chunk
    begin = chunk * block_edges
    stop = tl.minimum(begin + block_edges, edges)
    edge = begin + tl.arange(0, block_edges).to(tl.int64)
    row_dtype: tl.constexpr = tl.int64 if wide_rows else tl.int32
    row = tl.load(destinations_ptr + edge, edge < stop, 0).to(row_dtype)
    first_row = tl.load(destinations_ptr + begin).to(row_dtype)
    last_row = tl.load(destinations_ptr + stop - 1).to(row_dtype)
    prior = tl.load(destinations_ptr + begin - 1, begin > 0, -1).to(row_dtype)
    following = tl.load(destinations_ptr + stop, stop < edges, -1).to(row_dtype)
    # Only rows cut by an edge-chunk boundary enter the partial tape.
    first_partial = (first_row == prior) | ((first_row == last_row) & (last_row == following))
    last_partial = (last_row != first_row) & (last_row == following)
    if feature_tile == 0:
        # A row starts in this wave at its first cut chunk, including a continued first row.
        first_owner = first_partial & ((first_row != prior) | (local_chunk == 0))
        lane = tl.arange(0, 2)
        partial_row = tl.where(lane == 0, first_row, last_row).to(tl.int64)
        live_partial = tl.where(lane == 0, first_partial, last_partial)
        owner = tl.where(lane == 0, first_owner, last_partial)
        upper = tl.full((2,), 0, tl.int64)
        if first_owner | last_partial:
            high = tl.full((2,), edges, tl.int64)
            for _ in range(search_steps):
                active = owner & (upper < high)
                middle = upper + (high - upper) // 2
                key = tl.load(destinations_ptr + middle, active, 0).to(tl.int64)
                right = active & (key <= partial_row)
                upper = tl.where(right, middle + 1, upper)
                high = tl.where(active & ~right, middle, high)
        end_chunk = (upper - 1) // block_edges + 1
        local_end = tl.maximum(0, tl.minimum(end_chunk - chunk_base, wave_chunks))
        slot = local_chunk * 2 + lane
        carry_in = (lane == 0) & (local_chunk == 0) & (first_row == prior)
        carry_out = end_chunk > chunk_base + wave_chunks
        flags = carry_in.to(tl.int64) | (carry_out.to(tl.int64) << 1)
        # Fields are row, owning slot, exclusive end slot, and incoming/outgoing carry bits.
        tl.store(partial_rows_ptr + slot * 4, tl.where(live_partial, partial_row, -1))
        tl.store(partial_rows_ptr + slot * 4 + 1, tl.where(owner, slot, -1))
        tl.store(partial_rows_ptr + slot * 4 + 2, tl.where(owner, local_end * 2, 0))
        tl.store(partial_rows_ptr + slot * 4 + 3, tl.where(owner, flags, 0))
    local_column = feature_tile * block_features + tl.arange(0, block_features)
    column = tl.cast(feature_base, tl.int64) + local_column.to(tl.int64)
    column_live = (column < features) & (local_column < wave_features)
    edge_live = edge < stop
    product = _sum_scan_load(
        values_ptr,
        order_ptr,
        coefficient_ptr,
        edge,
        column,
        edge_live,
        edge_live[:, None] & column_live[None, :],
        features,
        use_float64,
        channels,
        value_layout,
        coefficient_layout,
        valid_rows_ptr,
        valid_row_stride,
    )
    labels = tl.broadcast_to(row[:, None], (block_edges, block_features))
    _, prefix = tl.associative_scan((labels, product), 0, keyed_scan_add)
    next_row = tl.load(destinations_ptr + edge + 1, edge + 1 < edges, -1).to(row_dtype)
    endpoint = edge_live & ((row != next_row) | (edge + 1 == stop))
    first_live = first_partial & (row == first_row)
    last_live = last_partial & (row == last_row)
    incomplete = first_live | last_live
    tl.store(
        output_ptr + row[:, None].to(tl.int64) * features + column[None, :],
        prefix,
        endpoint[:, None] & ~incomplete[:, None] & column_live[None, :],
    )
    slot = tl.where(last_live, 1, 0).to(tl.int64)
    tl.store(
        partial_ptr + (local_chunk * 2 + slot[:, None]) * wave_features + local_column[None, :],
        prefix,
        endpoint[:, None] & incomplete[:, None] & column_live[None, :],
    )


@triton.jit
def _ordered_product_merge(
    partial_rows_ptr,
    partial_ptr,
    carry_ptr,
    output_ptr,
    features,
    feature_base,
    wave_features,
    carry_slot,
    use_float64: tl.constexpr,
    block_features: tl.constexpr,
    block_partials: tl.constexpr,
):
    slot = tl.program_id(0).to(tl.int64)
    start = tl.load(partial_rows_ptr + slot * 4 + 1)
    if start >= 0:
        row = tl.load(partial_rows_ptr + slot * 4)
        stop = tl.load(partial_rows_ptr + slot * 4 + 2)
        flags = tl.load(partial_rows_ptr + slot * 4 + 3)
        local_column = tl.program_id(1) * block_features + tl.arange(0, block_features)
        column = tl.cast(feature_base, tl.int64) + local_column.to(tl.int64)
        column_live = (column < features) & (local_column < wave_features)
        work: tl.constexpr = tl.float64 if use_float64 else tl.float32
        accumulator = tl.full((block_features,), 0, work)
        if flags & 1:
            accumulator = tl.load(carry_ptr + (1 - carry_slot) * wave_features + local_column, column_live, 0)
        part_lane = tl.arange(0, block_partials).to(tl.int64)
        for first in range(start // 2, stop // 2, block_partials):
            chunk = first + part_lane
            first_partial_row = tl.load(partial_rows_ptr + chunk * 8, chunk < stop // 2, -1)
            partial_slot = (first_partial_row != row).to(tl.int64)
            value = tl.load(
                partial_ptr + (chunk[:, None] * 2 + partial_slot[:, None]) * wave_features + local_column[None, :],
                (chunk < stop // 2)[:, None] & column_live[None, :],
                0,
            )
            accumulator += tl.sum(value, 0)
        if flags & 2:
            tl.store(carry_ptr + carry_slot * wave_features + local_column, accumulator, column_live)
        else:
            tl.store(output_ptr + row * features + column, accumulator, column_live)


def _sum_indexed_ordered_products(
    values: Tensor,
    coefficients: Tensor,
    edge_order: Tensor,
    sorted_destinations: Tensor,
    rows: int,
    channels: int,
    *,
    valid_rows: Tensor | None = None,
    workspace_bytes: int = 16 << 20,
) -> Tensor:
    features = _flat_features(values)
    shape = (rows, *values.shape[1:])
    if values.shape[0] == 0 or features == 0 or rows == 0:
        return torch.zeros(shape, device=values.device, dtype=values.dtype)
    edges = values.shape[0]
    value_layout = csr_feature_layout(values)
    coefficient_layout = csr_feature_layout(coefficients)
    use_double = values.dtype == torch.float64
    width = 8 if use_double else 4
    target = cuda_device_caps(values.device)
    plan = resolve_sum_scan_plan(
        edges, features, width, target.resources.multiprocessor_count, workspace_bytes=workspace_bytes
    )
    minimum_features = min(features, plan.block_features)
    if workspace_bytes < 4 * minimum_features * width + 64:
        raise ValueError("Ordered product workspace cannot hold row descriptors, one edge chunk and its carry")
    feature_capacity = (workspace_bytes - 64) // (4 * width)
    feature_capacity = max(minimum_features, feature_capacity // plan.block_features * plan.block_features)
    wave_features = min(plan.wave_features, feature_capacity)
    available = workspace_bytes - 2 * wave_features * width
    max_feature_tiles = triton.cdiv(wave_features, plan.block_features)
    wave_chunks = min(
        plan.wave_chunks,
        available // (2 * (wave_features * width + 32)),
        CUDA_MAX_GRID_X // max_feature_tiles,
        CUDA_MAX_GRID_X // 2,
    )
    with cuda_device_context(values.device):
        out = torch.zeros(shape, device=values.device, dtype=values.dtype)
        partial_rows = torch.empty((wave_chunks * 2, 4), device=values.device, dtype=torch.int64)
        partials = torch.empty(
            (wave_chunks * 2, wave_features), device=values.device, dtype=torch.float64 if use_double else torch.float32
        )
        carry = torch.empty((2, wave_features), device=values.device, dtype=partials.dtype)
        for feature_base in range(0, features, wave_features):
            feature_tiles = triton.cdiv(min(wave_features, features - feature_base), plan.block_features)
            for wave, chunk_base in enumerate(range(0, plan.chunks, wave_chunks)):
                chunks = min(wave_chunks, plan.chunks - chunk_base)
                _ordered_product_chunks[(chunks * feature_tiles,)](
                    values,
                    coefficients,
                    valid_rows,
                    edge_order,
                    sorted_destinations,
                    partial_rows,
                    partials,
                    out,
                    edges,
                    rows,
                    features,
                    feature_base,
                    wave_features,
                    chunk_base,
                    chunks,
                    edges.bit_length(),
                    channels,
                    value_layout,
                    coefficient_layout,
                    0 if valid_rows is None else valid_rows.stride(0),
                    use_double,
                    plan.block_edges,
                    plan.block_features,
                    feature_tiles,
                    rows > (1 << 31) - 1,
                    num_warps=plan.num_warps,
                    enable_fp_fusion=False,
                )
                _ordered_product_merge[(chunks * 2, feature_tiles)](
                    partial_rows,
                    partials,
                    carry,
                    out,
                    features,
                    feature_base,
                    wave_features,
                    wave % 2,
                    use_double,
                    plan.block_features,
                    32,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
        return out
