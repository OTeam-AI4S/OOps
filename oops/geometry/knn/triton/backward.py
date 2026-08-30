# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from oops.runtime import CUDA_MAX_GRID_X, cuda_device_caps
from oops.sparse.csr.ordering import stable_destination_ordering

from .kernel import _distance_gradient_scale
from .profiles import MASKED_KNN
from .schedule import MaskedKnnProblem


@triton.jit
def _prepare_knn_targets(
    offsets_ptr,
    batch_indices_ptr,
    local_indices_ptr,
    valid_ptr,
    targets_ptr,
    num_points,
    num_edges,
    NUM_NEIGHBORS: tl.constexpr,
    BLOCK_EDGES: tl.constexpr,
):
    sentinel = tl.cast(num_points, tl.int64)
    for first_slot in tl.range(
        tl.program_id(0).to(tl.int64) * BLOCK_EDGES,
        tl.cast(num_edges, tl.int64),
        tl.num_programs(0).to(tl.int64) * BLOCK_EDGES,
    ):
        slot = first_slot + tl.arange(0, BLOCK_EDGES)
        in_bounds = slot < num_edges
        active = in_bounds & tl.load(valid_ptr + slot, in_bounds, False)
        query = slot // NUM_NEIGHBORS
        sample = tl.load(batch_indices_ptr + query, active, 0).to(tl.int64)
        start = tl.load(offsets_ptr + sample, active, 0).to(tl.int64)
        local = tl.load(local_indices_ptr + slot, active, 0).to(tl.int64)
        target = tl.where(active, start + local, sentinel)
        tl.store(targets_ptr + slot, target, in_bounds)


@triton.jit
def _knn_backward_atomic(
    upstream_ptr,
    coordinates_ptr,
    offsets_ptr,
    batch_indices_ptr,
    local_indices_ptr,
    valid_ptr,
    grad_accum_ptr,
    num_points,
    num_tiles,
    eps,
    NUM_NEIGHBORS: tl.constexpr,
    BLOCK_NEIGHBORS: tl.constexpr,
    BLOCK_QUERIES: tl.constexpr,
    seed_row_stride: tl.constexpr,
    seed_neighbor_stride: tl.constexpr,
    seed_negative: tl.constexpr,
):
    blocks: tl.constexpr = (NUM_NEIGHBORS + BLOCK_NEIGHBORS - 1) // BLOCK_NEIGHBORS
    for tile in tl.range(
        tl.program_id(0).to(tl.int64),
        tl.cast(num_tiles, tl.int64),
        tl.num_programs(0).to(tl.int64),
    ):
        query = (tile // blocks) * BLOCK_QUERIES + tl.arange(0, BLOCK_QUERIES)
        neighbor = (tile % blocks) * BLOCK_NEIGHBORS + tl.arange(0, BLOCK_NEIGHBORS)
        slot = query[:, None] * NUM_NEIGHBORS + neighbor[None, :]
        in_bounds = (query[:, None] < num_points) & (neighbor[None, :] < NUM_NEIGHBORS)
        active = in_bounds & tl.load(valid_ptr + slot, in_bounds, False)
        sample = tl.load(batch_indices_ptr + query, query < num_points, 0).to(tl.int64)
        start = tl.load(offsets_ptr + sample, query < num_points, 0).to(tl.int64)
        target = start[:, None] + tl.load(local_indices_ptr + slot, active, 0).to(tl.int64)
        seed_offset = slot
        if seed_row_stride is not None:
            seed_offset = query[:, None] * seed_row_stride + neighbor[None, :] * seed_neighbor_stride
        gx, gy, gz = _distance_gradient_scale(
            coordinates_ptr,
            upstream_ptr,
            query[:, None],
            target,
            seed_offset,
            eps,
            active,
            seed_negative,
        )
        # Combine the query contribution in FP32 before the atomic update.
        # Targets are scattered and may be shared between queries.
        query_base = query * 3
        target_base = target * 3
        tl.atomic_add(grad_accum_ptr + query_base, tl.sum(gx, 1), mask=query < num_points, sem="relaxed")
        tl.atomic_add(grad_accum_ptr + query_base + 1, tl.sum(gy, 1), mask=query < num_points, sem="relaxed")
        tl.atomic_add(grad_accum_ptr + query_base + 2, tl.sum(gz, 1), mask=query < num_points, sem="relaxed")
        tl.atomic_add(grad_accum_ptr + target_base, -gx, mask=active, sem="relaxed")
        tl.atomic_add(grad_accum_ptr + target_base + 1, -gy, mask=active, sem="relaxed")
        tl.atomic_add(grad_accum_ptr + target_base + 2, -gz, mask=active, sem="relaxed")


@triton.jit
def _knn_backward_deterministic(
    upstream_ptr,
    coordinates_ptr,
    offsets_ptr,
    batch_indices_ptr,
    local_indices_ptr,
    valid_ptr,
    order_ptr,
    boundaries_ptr,
    output_ptr,
    num_points,
    eps,
    NUM_NEIGHBORS: tl.constexpr,
    BLOCK_EDGES: tl.constexpr,
    seed_row_stride: tl.constexpr,
    seed_neighbor_stride: tl.constexpr,
    seed_negative: tl.constexpr,
):
    lanes = tl.arange(0, BLOCK_EDGES).to(tl.int64)
    for point in tl.range(
        tl.program_id(0).to(tl.int64),
        tl.cast(num_points, tl.int64),
        tl.num_programs(0).to(tl.int64),
    ):
        sample = tl.load(batch_indices_ptr + point).to(tl.int64)
        sample_start = tl.load(offsets_ptr + sample).to(tl.int64)
        sum_x = tl.zeros((BLOCK_EDGES,), dtype=tl.float32)
        sum_y = tl.zeros((BLOCK_EDGES,), dtype=tl.float32)
        sum_z = tl.zeros((BLOCK_EDGES,), dtype=tl.float32)

        for k_start in range(0, tl.cast(NUM_NEIGHBORS, tl.int64), BLOCK_EDGES):
            k = k_start + lanes
            in_bounds = k < NUM_NEIGHBORS
            slot = point * NUM_NEIGHBORS + k
            active = in_bounds & tl.load(valid_ptr + slot, in_bounds, False)
            target = sample_start + tl.load(local_indices_ptr + slot, active, 0).to(tl.int64)
            seed_offset = slot if seed_row_stride is None else point * seed_row_stride + k * seed_neighbor_stride
            gx, gy, gz = _distance_gradient_scale(
                coordinates_ptr,
                upstream_ptr,
                point,
                target,
                seed_offset,
                eps,
                active,
                seed_negative,
            )
            sum_x += gx
            sum_y += gy
            sum_z += gz

        in_start = tl.load(boundaries_ptr + point).to(tl.int64)
        in_stop = tl.load(boundaries_ptr + point + 1).to(tl.int64)
        for edge_pos in range(in_start, in_stop, BLOCK_EDGES):
            pos = edge_pos + lanes
            active = pos < in_stop
            slot = tl.load(order_ptr + pos, active, 0).to(tl.int64)
            query = slot // NUM_NEIGHBORS
            k = slot - query * NUM_NEIGHBORS
            seed_offset = slot if seed_row_stride is None else query * seed_row_stride + k * seed_neighbor_stride
            gx, gy, gz = _distance_gradient_scale(
                coordinates_ptr,
                upstream_ptr,
                query,
                point,
                seed_offset,
                eps,
                active,
                seed_negative,
            )
            sum_x -= gx
            sum_y -= gy
            sum_z -= gz

        out_base = point * 3
        tl.store(output_ptr + out_base, tl.sum(sum_x, axis=0))
        tl.store(output_ptr + out_base + 1, tl.sum(sum_y, axis=0))
        tl.store(output_ptr + out_base + 2, tl.sum(sum_z, axis=0))


def _backward(
    upstream: Tensor,
    coordinates: Tensor,
    offsets: Tensor,
    batch_indices: Tensor,
    local_indices: Tensor,
    valid: Tensor,
    num_neighbors: int,
    eps: float,
) -> Tensor:
    num_points = coordinates.shape[0]
    num_edges = local_indices.numel()
    if num_points == 0 or num_edges == 0 or num_neighbors == 0:
        return torch.zeros_like(coordinates)
    seed_row_stride, seed_neighbor_stride = (None, 1) if upstream.is_contiguous() else upstream.stride()
    seed_negative = upstream.is_neg()
    problem = MaskedKnnProblem(
        total_points=num_points,
        num_samples=max(0, offsets.shape[0] - 1),
        num_neighbors=num_neighbors,
        dtype=coordinates.dtype,
    )
    target = cuda_device_caps(coordinates.device)

    if not torch.are_deterministic_algorithms_enabled():
        config = MASKED_KNN.resolve_backward_atomic(problem, target=target)
        grad_accum = torch.zeros((num_points, 3), device=coordinates.device, dtype=torch.float32)
        block_neighbors = min(triton.next_power_of_2(num_neighbors), config.block_edges)
        block_queries = config.block_edges // block_neighbors
        num_tiles = triton.cdiv(num_points, block_queries) * triton.cdiv(num_neighbors, block_neighbors)
        grid = (min(num_tiles, CUDA_MAX_GRID_X),)
        _knn_backward_atomic[grid](
            upstream,
            coordinates,
            offsets,
            batch_indices,
            local_indices,
            valid,
            grad_accum,
            num_points,
            num_tiles,
            eps,
            NUM_NEIGHBORS=num_neighbors,
            BLOCK_NEIGHBORS=block_neighbors,
            BLOCK_QUERIES=block_queries,
            seed_row_stride=seed_row_stride,
            seed_neighbor_stride=seed_neighbor_stride,
            seed_negative=seed_negative,
            num_warps=config.num_warps,
            enable_reflect_ftz=False,
        )
        return grad_accum.to(coordinates.dtype)

    config = MASKED_KNN.resolve_backward_deterministic(problem, target=target)
    targets = torch.empty((num_edges,), device=coordinates.device, dtype=torch.int64)
    _prepare_knn_targets[(min(triton.cdiv(num_edges, 256), CUDA_MAX_GRID_X),)](
        offsets,
        batch_indices,
        local_indices,
        valid,
        targets,
        num_points,
        num_edges,
        NUM_NEIGHBORS=num_neighbors,
        BLOCK_EDGES=256,
        num_warps=4,
    )
    order, boundaries = stable_destination_ordering(targets, num_points)
    output = torch.empty_like(coordinates)
    grid = (min(num_points, CUDA_MAX_GRID_X),)
    _knn_backward_deterministic[grid](
        upstream,
        coordinates,
        offsets,
        batch_indices,
        local_indices,
        valid,
        order,
        boundaries,
        output,
        num_points,
        eps,
        NUM_NEIGHBORS=num_neighbors,
        BLOCK_EDGES=config.block_edges,
        seed_row_stride=seed_row_stride,
        seed_neighbor_stride=seed_neighbor_stride,
        seed_negative=seed_negative,
        num_warps=config.num_warps,
        enable_reflect_ftz=False,
    )
    return output
