# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from oops.core.triton import negate_float_bits
from oops.core.triton_rank import stable_topk

_UINT64_MAX = tl.constexpr(0xFFFFFFFFFFFFFFFF)
_UINT32_MASK = tl.constexpr(0xFFFFFFFF)
_FLOAT32_MAX = tl.constexpr(3.4028234663852886e38)


@triton.jit
def _smoothed_distance(distance_sq, eps):
    return libdevice.sqrt_rn(distance_sq + eps)


@triton.jit
def _sum_squares(dx, dy, dz):
    return dx * dx + dy * dy + dz * dz


@triton.jit
def _bounded_square(raw):
    return tl.minimum(tl.where(raw == raw, raw, _FLOAT32_MAX), _FLOAT32_MAX)


@triton.jit(noinline=True)
def _rank_wide_indices(
    coordinates_ptr,
    mask_ptr,
    distances_ptr,
    local_indices_ptr,
    valid_ptr,
    query,
    sample_start,
    sample_stop,
    query_x,
    query_y,
    query_z,
    eps,
    NUM_NEIGHBORS: tl.constexpr,
    LOG_TOPK: tl.constexpr,
    LOG_KEY: tl.constexpr,
):
    TOPK: tl.constexpr = 1 << LOG_TOPK
    BLOCK_KEY: tl.constexpr = 1 << LOG_KEY
    key_lanes = tl.arange(0, BLOCK_KEY)
    output_lanes = tl.arange(0, TOPK)
    invalid: tl.constexpr = 0x7FFFFFFFFFFFFFFF
    previous_score = tl.full((), float("inf"), tl.float32)
    previous_index = tl.full((), -1, tl.int64)
    maximum_square = tl.full((), 0.0, tl.float32)
    scan_stop = sample_stop
    for output_begin in range(0, tl.cast(NUM_NEIGHBORS, tl.int64), TOPK):
        best_scores = tl.full((TOPK,), -float("inf"), tl.float32)
        best_indices = tl.full((TOPK,), invalid, tl.int64)
        for key_begin in range(sample_start, scan_stop, BLOCK_KEY):
            keys = key_begin + key_lanes
            in_range = keys < sample_stop
            live = in_range & (tl.load(mask_ptr + keys, in_range, 0) != 0)
            key_x = tl.load(coordinates_ptr + keys * 3, live, 0.0).to(tl.float32)
            key_y = tl.load(coordinates_ptr + keys * 3 + 1, live, 0.0).to(tl.float32)
            key_z = tl.load(coordinates_ptr + keys * 3 + 2, live, 0.0).to(tl.float32)
            score = -_bounded_square(_sum_squares(query_x - key_x, query_y - key_y, query_z - key_z))
            index = keys - sample_start
            if NUM_NEIGHBORS > TOPK:
                live &= (score < previous_score) | ((score == previous_score) & (index > previous_index))
            candidate_scores, candidate_indices, _ = stable_topk(
                tl.where(live, score, -float("inf")),
                tl.where(live, index, invalid),
                tl.zeros((BLOCK_KEY,), tl.int32),
                LOG_KEY,
                LOG_TOPK,
            )
            best_scores, best_indices, _ = stable_topk(
                tl.cat(best_scores, candidate_scores),
                tl.cat(best_indices, candidate_indices),
                tl.zeros((2 * TOPK,), tl.int32),
                LOG_TOPK + 1,
                LOG_TOPK,
            )

        if NUM_NEIGHBORS > TOPK:
            previous_score = tl.min(best_scores, axis=0)
            previous_index = tl.max(tl.where(best_scores == previous_score, best_indices, 0), axis=0)
            scan_stop = tl.where(previous_index != invalid, scan_stop, sample_start)
        slots = output_begin + output_lanes
        write = slots < NUM_NEIGHBORS
        live = write & (best_indices != invalid)
        squares = tl.where(live, -best_scores, 0.0)
        maximum_square = tl.maximum(maximum_square, tl.max(squares, axis=0))
        selected = _smoothed_distance(squares, eps)
        filler = _smoothed_distance(maximum_square, eps) + 1.0
        offset = query * NUM_NEIGHBORS + slots
        tl.store(distances_ptr + offset, tl.where(live, selected, filler), mask=write)
        tl.store(local_indices_ptr + offset, tl.where(live, best_indices, 0), mask=write)
        tl.store(valid_ptr + offset, live, mask=write)


@triton.constexpr_function
def _log2(size):
    return size.bit_length() - 1


@triton.jit
def _merge_scores(best_scores, candidate_scores):
    # Opposite pairs of descending lists leave a bitonic sequence of the K winners.
    size: tl.constexpr = best_scores.shape[0]
    log_size: tl.constexpr = _log2(size)
    winners = tl.maximum(best_scores, tl.flip(candidate_scores, 0))
    for bit in tl.static_range(log_size - 1, -1, -1):
        pairs = tl.reshape(winners, (size // (2 << bit), 2, 1 << bit))
        other = tl.reshape(pairs ^ tl.xor_sum(pairs, 1, keep_dims=True), (size,))
        high = (tl.arange(0, size) & (1 << bit)) == 0
        winners = tl.where((winners < other) == high, other, winners)
    return winners


@triton.jit
def _segmented_masked_knn_forward(
    coordinates_ptr,
    mask_ptr,
    offsets_ptr,
    batch_indices_ptr,
    distances_ptr,
    local_indices_ptr,
    valid_ptr,
    eps,
    num_points,
    PACKED_POINTS: tl.constexpr,
    NUM_NEIGHBORS: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_KEY: tl.constexpr,
    SCORE_MERGE: tl.constexpr,
    LOG_TOPK: tl.constexpr,
    LOG_KEY: tl.constexpr,
):
    first = tl.program_id(0).to(tl.int64)
    stride = tl.num_programs(0).to(tl.int64)
    for query in range(first, tl.cast(num_points, tl.int64), stride):
        sample = tl.load(batch_indices_ptr + query).to(tl.int64)
        sample_start = tl.load(offsets_ptr + sample).to(tl.int64)
        sample_stop = tl.load(offsets_ptr + sample + 1).to(tl.int64)
        query_valid = tl.load(mask_ptr + query) != 0
        scan_stop = tl.where(query_valid, sample_stop, sample_start)

        query_x = tl.load(coordinates_ptr + query * 3, mask=query_valid, other=0.0).to(tl.float32)
        query_y = tl.load(coordinates_ptr + query * 3 + 1, mask=query_valid, other=0.0).to(tl.float32)
        query_z = tl.load(coordinates_ptr + query * 3 + 2, mask=query_valid, other=0.0).to(tl.float32)

        key_lanes = tl.arange(0, BLOCK_KEY)
        output_lanes = tl.arange(0, TOPK)
        if PACKED_POINTS is not None:
            wide_indices = query_valid & (sample_stop - sample_start > PACKED_POINTS)
        else:
            wide_indices = False
        if not wide_indices:
            score_limit = tl.full((), _UINT64_MAX, tl.uint64)
            maximum_distance_sq = tl.full((), 0.0, tl.float32)
            # Begin near the query. Spatially local samples can reject distant
            # tiles once the first neighbors establish a small radius.
            first_block = (query - sample_start) // BLOCK_KEY * BLOCK_KEY
            scan_width = tl.cdiv(sample_stop - sample_start, BLOCK_KEY) * BLOCK_KEY
            for output_begin in range(0, tl.cast(NUM_NEIGHBORS, tl.int64), TOPK):
                best_scores = tl.zeros((TOPK,), dtype=tl.uint64)
                pending = tl.zeros((BLOCK_KEY,), dtype=tl.uint64)
                cutoff = tl.full((), 0, tl.uint64)
                for chunk in range(sample_start, scan_stop, BLOCK_KEY):
                    key_begin = chunk + first_block
                    key_begin = tl.where(key_begin < sample_stop, key_begin, key_begin - scan_width)
                    keys = key_begin + key_lanes
                    in_range = keys < sample_stop
                    candidate_valid = in_range & query_valid
                    candidate_valid &= tl.load(mask_ptr + keys, mask=in_range, other=0) != 0

                    key_x = tl.load(coordinates_ptr + keys * 3, mask=candidate_valid, other=0.0).to(tl.float32)
                    key_y = tl.load(coordinates_ptr + keys * 3 + 1, mask=candidate_valid, other=0.0).to(tl.float32)
                    key_z = tl.load(coordinates_ptr + keys * 3 + 2, mask=candidate_valid, other=0.0).to(tl.float32)
                    dx, dy, dz = query_x - key_x, query_y - key_y, query_z - key_z
                    raw = _sum_squares(dx, dy, dz)
                    distance_sq = _bounded_square(raw)
                    distance_bits = distance_sq.to(tl.uint32, bitcast=True).to(tl.uint64)
                    composite = (distance_bits << 32) | (keys - sample_start).to(tl.uint64)
                    scores = _UINT64_MAX - composite
                    if NUM_NEIGHBORS > TOPK:
                        candidate_valid &= scores <= score_limit
                    # Each lane buffers one competitive key. Merge the entire
                    # buffer before any lane would overwrite its pending key.
                    scores = tl.where(candidate_valid, scores, 0)
                    collision = (pending != 0) & (scores > cutoff)
                    if tl.max(collision.to(tl.int32), 0) != 0:
                        best_scores = SCORE_MERGE(best_scores, tl.topk(pending, TOPK))
                        rank: tl.constexpr = min(NUM_NEIGHBORS, TOPK) - 1
                        cutoff = tl.max(tl.where(output_lanes == rank, best_scores, 0), 0)
                        pending = tl.zeros((BLOCK_KEY,), dtype=tl.uint64)
                    pending = tl.where(scores > cutoff, scores, pending)

                if tl.max((pending != 0).to(tl.int32), 0) != 0:
                    best_scores = SCORE_MERGE(best_scores, tl.topk(pending, TOPK))
                if NUM_NEIGHBORS > TOPK:
                    # Each packed score is unique within its sample.
                    score_limit = tl.maximum(tl.min(best_scores, axis=0), 1) - 1
                    scan_stop = tl.where(score_limit != 0, scan_stop, sample_start)
                output_slots = output_begin + output_lanes
                output_mask = output_slots < NUM_NEIGHBORS
                selected_valid = output_mask & (best_scores != 0)
                selected_composite = _UINT64_MAX - best_scores
                selected_local = (selected_composite & _UINT32_MASK).to(tl.int64)
                selected_local = tl.where(selected_valid, selected_local, 0)
                distance_bits = (selected_composite >> 32).to(tl.uint32)
                selected_distance_sq = tl.where(selected_valid, distance_bits.to(tl.float32, bitcast=True), 0.0)
                # A row with missing slots has already selected every valid target.
                maximum_distance_sq = tl.maximum(maximum_distance_sq, tl.max(selected_distance_sq, axis=0))
                selected_distances = _smoothed_distance(selected_distance_sq, eps)
                filler = tl.where(query_valid, _smoothed_distance(maximum_distance_sq, eps) + 1.0, 1.0)
                output_offsets = query * NUM_NEIGHBORS + output_slots
                tl.store(
                    distances_ptr + output_offsets,
                    tl.where(selected_valid, selected_distances, filler),
                    mask=output_mask,
                )
                tl.store(local_indices_ptr + output_offsets, selected_local, mask=output_mask)
                tl.store(valid_ptr + output_offsets, selected_valid, mask=output_mask)

        if wide_indices:
            _rank_wide_indices(
                coordinates_ptr,
                mask_ptr,
                distances_ptr,
                local_indices_ptr,
                valid_ptr,
                query,
                sample_start,
                sample_stop,
                query_x,
                query_y,
                query_z,
                eps,
                NUM_NEIGHBORS,
                LOG_TOPK,
                LOG_KEY,
            )


@triton.jit
def _distance_gradient_scale(
    coordinates_ptr,
    upstream_ptr,
    query,
    target,
    seed_offset,
    eps,
    edge_mask,
    seed_negative: tl.constexpr,
):
    pointer_broadcast = tl.zeros(edge_mask.shape, dtype=tl.int64)
    query_base = query * 3 + pointer_broadcast
    target_base = target * 3 + pointer_broadcast
    qx = tl.load(coordinates_ptr + query_base, mask=edge_mask, other=0.0).to(tl.float32)
    kx = tl.load(coordinates_ptr + target_base, mask=edge_mask, other=0.0).to(tl.float32)
    qy = tl.load(coordinates_ptr + query_base + 1, mask=edge_mask, other=0.0).to(tl.float32)
    ky = tl.load(coordinates_ptr + target_base + 1, mask=edge_mask, other=0.0).to(tl.float32)
    qz = tl.load(coordinates_ptr + query_base + 2, mask=edge_mask, other=0.0).to(tl.float32)
    kz = tl.load(coordinates_ptr + target_base + 2, mask=edge_mask, other=0.0).to(tl.float32)
    delta_x, delta_y, delta_z = qx - kx, qy - ky, qz - kz
    raw_distance_sq = _sum_squares(delta_x, delta_y, delta_z)
    finite_distance = raw_distance_sq < float("inf")
    distance_sq = _bounded_square(raw_distance_sq)
    distance = _smoothed_distance(distance_sq, eps)
    active = edge_mask & finite_distance & (distance > 0.0) & (distance < float("inf"))
    radius = tl.where(active, distance, 1.0)
    inverse_distance = 1.0 / radius
    upstream = tl.load(upstream_ptr + seed_offset, mask=active, other=0.0)
    if seed_negative:
        upstream = tl.where(active, negate_float_bits(upstream), upstream)
    upstream = upstream.to(tl.float32)
    bound = tl.abs(upstream)
    # A rounded unit direction can slightly exceed one.
    grad_x = tl.clamp((delta_x * inverse_distance) * upstream, -bound, bound, tl.PropagateNan.ALL)
    grad_y = tl.clamp((delta_y * inverse_distance) * upstream, -bound, bound, tl.PropagateNan.ALL)
    grad_z = tl.clamp((delta_z * inverse_distance) * upstream, -bound, bound, tl.PropagateNan.ALL)
    grad_x = tl.where(active, grad_x, 0.0).to(tl.float32)
    grad_y = tl.where(active, grad_y, 0.0).to(tl.float32)
    grad_z = tl.where(active, grad_z, 0.0).to(tl.float32)
    return grad_x, grad_y, grad_z
