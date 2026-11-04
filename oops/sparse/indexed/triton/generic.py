# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import math

import torch
from torch import Tensor

from oops.core.math import ceil_div
from oops.runtime import (
    CUDA_MAX_GRID_X,
    INT32_MAX,
    cuda_device_caps,
    cuda_device_context,
    empty_contiguous,
    resolve_neg_preserving_broadcast,
)

from .kernel import (
    _gather,
    _prepare_runs,
    _radix_histogram,
    _radix_scan,
    _radix_scatter,
    _reduce_runs,
)
from .layout import _feature_layout
from .profiles import resolve_schedule
from .schedule import IndexedGatherProblem, IndexedReductionProblem

_MAX_RADIX_BITS = 10
_SCAN_BLOCK_TILES = 512


def _run_gather(values: Tensor, indices: Tensor, *, coefficients: Tensor | None = None) -> Tensor:
    indices = resolve_neg_preserving_broadcast(indices)
    shape = tuple(values.shape[1:])
    features, edges = math.prod(shape), indices.shape[0]
    if not features or not edges:
        return empty_contiguous((edges, *shape), device=values.device, dtype=values.dtype)
    output = torch.empty((edges, *shape), device=values.device, dtype=values.dtype)
    target = cuda_device_caps(values.device)
    schedule = resolve_schedule(target)
    problem = IndexedGatherProblem(edges, features, values.dtype, values.is_contiguous())
    plan = schedule.resolve_gather(problem)
    with cuda_device_context(values.device):
        _gather.run(
            values,
            indices,
            output,
            coefficients,
            edges,
            values.shape[0],
            features,
            1 if coefficients is None else shape[-1],
            _feature_layout(values),
            _feature_layout(coefficients),
            indices.stride(0),
            features % plan.block_features == 0,
            plan.index_int32,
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
    tiles = ceil_div(edges, block_edges)
    active_bits = max(1, (size - 1).bit_length())
    # Balance digits across passes. A final pass with just a few
    # significant bits would still pay for all the histogram buckets.
    passes = ceil_div(active_bits, _MAX_RADIX_BITS)
    radix_bits = max(5, ceil_div(active_bits, passes))
    radix = 1 << radix_bits

    key_dtype = torch.int32 if size < INT32_MAX else torch.int64
    order_dtype = torch.int32 if edges <= INT32_MAX else torch.int64

    counts = torch.empty((radix, tiles), device=indices.device, dtype=order_dtype)
    totals = torch.empty((radix,), device=indices.device, dtype=order_dtype)
    keys_out = torch.empty((edges,), device=indices.device, dtype=key_dtype)
    order_out = torch.empty((edges,), device=indices.device, dtype=order_dtype)
    keys_alt = torch.empty_like(keys_out) if passes > 1 else keys_out
    order_alt = torch.empty_like(order_out) if passes > 1 else order_out

    tile_grid = (min(tiles, CUDA_MAX_GRID_X),)
    scan_grid = (radix,)
    index_stride = indices.stride(0)

    keys_src, order_src = indices, order_out
    keys_dst, order_dst = keys_out, order_out
    for step in range(passes):
        first_pass = step == 0
        shift = step * radix_bits
        stride = index_stride if first_pass else 1
        _radix_histogram.run(
            keys_src,
            counts,
            edges,
            stride,
            shift,
            first_pass,
            radix,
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
            radix,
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
    *,
    coefficients: Tensor | None = None,
    factors: Tensor | None = None,
    products: Tensor | None = None,
) -> Tensor:
    indices = resolve_neg_preserving_broadcast(indices)
    shape = tuple(values.shape[1:])
    features, edges = math.prod(shape), values.shape[0]
    if not features or not size:
        return empty_contiguous((size, *shape), device=values.device, dtype=values.dtype)
    if not edges:
        if base is None:
            return torch.zeros((size, *shape), device=values.device, dtype=values.dtype)
        return base.clone(memory_format=torch.contiguous_format)

    schedule = resolve_schedule(cuda_device_caps(values.device))
    contiguous = values.is_contiguous() and (factors is None or factors.is_contiguous())
    plan = schedule.resolve(IndexedReductionProblem(size, edges, features, values.dtype, contiguous))
    device = values.device
    with cuda_device_context(device):
        if sorted_indices:
            keys, order = indices, None
        else:
            keys, order = _sort_indices(indices, size, plan.radix_log_block)
        ranges = torch.zeros((2, size), device=device, dtype=torch.int32 if edges <= INT32_MAX else torch.int64)
        work = torch.float64 if values.dtype == torch.float64 else torch.float32
        partial = torch.empty((edges // plan.chunk_edges, features), device=device, dtype=work)
        channels = 1 if coefficients is None else shape[-1]
        layout = channels, _feature_layout(values), _feature_layout(coefficients), _feature_layout(factors)
        _prepare_runs.run(
            keys,
            order,
            values,
            coefficients,
            factors,
            products,
            ranges,
            partial,
            edges,
            size,
            features,
            plan.prepare_programs,
            plan.feature_groups,
            keys.stride(0),
            *layout,
            plan.chunk_edges,
            plan.partial_features,
            features % plan.partial_features == 0,
            grid=(min(plan.prepare_programs, CUDA_MAX_GRID_X),),
            num_warps=4,
            enable_fp_fusion=False,
            warmup=False,
        )
        del keys
        output = torch.empty((size, *shape), device=device, dtype=values.dtype)
        _reduce_runs.run(
            ranges,
            order,
            values,
            coefficients,
            factors,
            products,
            base,
            partial,
            output,
            size,
            features,
            plan.programs,
            *layout,
            _feature_layout(base),
            plan.chunk_edges,
            plan.block_rows,
            plan.block_edges,
            plan.block_features,
            features % plan.block_features == 0,
            grid=(min(plan.programs, CUDA_MAX_GRID_X),),
            num_warps=plan.num_warps,
            enable_fp_fusion=False,
            warmup=False,
        )
        return output


def reduce_indexed_products(
    values: Tensor,
    indices: Tensor,
    size: int,
    coefficients: Tensor,
    factors: Tensor | None,
) -> tuple[Tensor | None, Tensor]:
    # Each edge needs its own coefficient times the destination feature
    # only when the edge gradient is requested.
    products = torch.empty(values.shape, dtype=values.dtype, device=values.device) if factors is not None else None
    total = _run_forward(
        None, indices, values, size, False, coefficients=coefficients, factors=factors, products=products
    )
    return products, total
