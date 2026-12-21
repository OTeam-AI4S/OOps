# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from oops.core.triton import atomic_add_gradient, divide_rn, negate_float_bits, paged_program_id

from .kernel import _decode_row_offset


@triton.jit
def _atomic_add_chain_forces(
    batch_grad_ptr,
    chain,
    force_x,
    force_y,
    force_z,
    active,
    BLOCK_PAIRS: tl.constexpr,
):
    lanes: tl.constexpr = BLOCK_PAIRS if BLOCK_PAIRS < 32 else 32
    groups: tl.constexpr = BLOCK_PAIRS // lanes
    lane = tl.arange(0, lanes)[None, :]
    chain_2d = tl.reshape(chain, (groups, lanes))
    active_2d = tl.reshape(active, (groups, lanes))
    fx_2d = tl.reshape(force_x, (groups, lanes))
    fy_2d = tl.reshape(force_y, (groups, lanes))
    fz_2d = tl.reshape(force_z, (groups, lanes))

    # The active lanes form a prefix. Every nonempty group starts at lane zero.
    tail_lane = tl.max(tl.where(active_2d, lane, 0), axis=1)[:, None]
    head_chain = tl.gather(chain_2d, tl.full((groups, 1), 0, tl.int32), axis=1)
    tail_chain = tl.gather(chain_2d, tail_lane, axis=1)

    match_head = active_2d & (chain_2d == head_chain)
    match_tail = active_2d & (~match_head) & (chain_2d == tail_chain)
    lead_head = active_2d & (lane == 0)
    lead_tail = match_tail & (lane == tail_lane)
    unmatched = active_2d & (~match_head) & (~match_tail)

    head_fx = tl.sum(tl.where(match_head, fx_2d, 0.0), axis=1)[:, None]
    head_fy = tl.sum(tl.where(match_head, fy_2d, 0.0), axis=1)[:, None]
    head_fz = tl.sum(tl.where(match_head, fz_2d, 0.0), axis=1)[:, None]
    tail_fx = tl.sum(tl.where(match_tail, fx_2d, 0.0), axis=1)[:, None]
    tail_fy = tl.sum(tl.where(match_tail, fy_2d, 0.0), axis=1)[:, None]
    tail_fz = tl.sum(tl.where(match_tail, fz_2d, 0.0), axis=1)[:, None]

    emit = lead_head | lead_tail | unmatched
    emit_fx = tl.where(lead_head, head_fx, tl.where(lead_tail, tail_fx, fx_2d))
    emit_fy = tl.where(lead_head, head_fy, tl.where(lead_tail, tail_fy, fy_2d))
    emit_fz = tl.where(lead_head, head_fz, tl.where(lead_tail, tail_fz, fz_2d))
    # Consumers read the accumulated forces in later kernels on this stream.
    offset = chain_2d * 3
    atomic_add_gradient(batch_grad_ptr, offset, emit_fx, emit)
    atomic_add_gradient(batch_grad_ptr, offset + 1, emit_fy, emit)
    atomic_add_gradient(batch_grad_ptr, offset + 2, emit_fz, emit)


@triton.jit
def _load_normalized_center(
    centers_ptr,
    counts_ptr,
    batch_index,
    chain_index,
    centers_batch_stride,
    centers_chain_stride,
    centers_channel_stride,
    counts_stride,
    active,
    NEGATE_CENTERS: tl.constexpr,
    COORDINATE_DTYPE: tl.constexpr,
    WORK_DTYPE: tl.constexpr,
):
    count = tl.maximum(tl.load(counts_ptr + chain_index * counts_stride, active, 1), 1).to(WORK_DTYPE)
    base = batch_index * centers_batch_stride + chain_index * centers_chain_stride
    sum_x = tl.load(centers_ptr + base, active, 0.0)
    sum_y = tl.load(centers_ptr + base + centers_channel_stride, active, 0.0)
    sum_z = tl.load(centers_ptr + base + 2 * centers_channel_stride, active, 0.0)
    if NEGATE_CENTERS:
        sum_x = negate_float_bits(sum_x)
        sum_y = negate_float_bits(sum_y)
        sum_z = negate_float_bits(sum_z)
    center_x = divide_rn(sum_x.to(WORK_DTYPE), count).to(COORDINATE_DTYPE).to(WORK_DTYPE)
    center_y = divide_rn(sum_y.to(WORK_DTYPE), count).to(COORDINATE_DTYPE).to(WORK_DTYPE)
    center_z = divide_rn(sum_z.to(WORK_DTYPE), count).to(COORDINATE_DTYPE).to(WORK_DTYPE)
    return center_x, center_y, center_z


@triton.jit
def _load_pair_parameter(
    ptr,
    row_offset,
    pair_offset,
    pair_stride,
    active,
    MODE: tl.constexpr,
    NEGATE: tl.constexpr,
    WORK_DTYPE: tl.constexpr,
):
    if MODE == 0:
        loaded = tl.load(ptr)
    elif MODE == 1:
        loaded = tl.load(ptr + pair_offset * pair_stride, active, 0.0)
    else:
        loaded = tl.load(ptr + row_offset + pair_offset * pair_stride, active, 0.0)
    if NEGATE:
        loaded = negate_float_bits(loaded)
    return loaded.to(WORK_DTYPE)


@triton.jit
def _evaluate_pair_geometry(
    centers_ptr,
    counts_ptr,
    chain_pair_index_ptr,
    lower_bound_ptr,
    slope_ptr,
    batch_index,
    pair_offset,
    storage_chains,
    pair_row_stride,
    pair_column_stride,
    centers_batch_stride,
    centers_chain_stride,
    centers_channel_stride,
    counts_stride,
    lower_bound_row_offset,
    lower_bound_pair_stride,
    slope_row_offset,
    slope_pair_stride,
    active,
    SINGLE_PAIR: tl.constexpr,
    LOWER_BOUND_MODE: tl.constexpr,
    SLOPE_MODE: tl.constexpr,
    NEGATE_CENTERS: tl.constexpr,
    NEGATE_CHAIN_PAIR_INDEX: tl.constexpr,
    NEGATE_LOWER_BOUND: tl.constexpr,
    NEGATE_SLOPE: tl.constexpr,
    COORDINATE_DTYPE: tl.constexpr,
    WORK_DTYPE: tl.constexpr,
    BLOCK_PAIRS: tl.constexpr,
):
    source_pair = tl.zeros([BLOCK_PAIRS], dtype=tl.int64) if SINGLE_PAIR else pair_offset
    first_chain = tl.load(chain_pair_index_ptr + source_pair * pair_column_stride, active, 0).to(tl.int64)
    second_chain = tl.load(chain_pair_index_ptr + pair_row_stride + source_pair * pair_column_stride, active, 0).to(
        tl.int64
    )
    if NEGATE_CHAIN_PAIR_INDEX:
        first_chain = -first_chain
        second_chain = -second_chain
    first_chain = tl.minimum(tl.maximum(first_chain, 0), storage_chains - 1)
    second_chain = tl.minimum(tl.maximum(second_chain, 0), storage_chains - 1)

    first_x, first_y, first_z = _load_normalized_center(
        centers_ptr,
        counts_ptr,
        batch_index,
        first_chain,
        centers_batch_stride,
        centers_chain_stride,
        centers_channel_stride,
        counts_stride,
        active,
        NEGATE_CENTERS,
        COORDINATE_DTYPE,
        WORK_DTYPE,
    )
    second_x, second_y, second_z = _load_normalized_center(
        centers_ptr,
        counts_ptr,
        batch_index,
        second_chain,
        centers_batch_stride,
        centers_chain_stride,
        centers_channel_stride,
        counts_stride,
        active,
        NEGATE_CENTERS,
        COORDINATE_DTYPE,
        WORK_DTYPE,
    )
    delta_x = (first_x - second_x).to(COORDINATE_DTYPE).to(WORK_DTYPE)
    delta_y = (first_y - second_y).to(COORDINATE_DTYPE).to(WORK_DTYPE)
    delta_z = (first_z - second_z).to(COORDINATE_DTYPE).to(WORK_DTYPE)
    distance = (
        libdevice.sqrt(delta_x * delta_x + delta_y * delta_y + delta_z * delta_z).to(COORDINATE_DTYPE).to(WORK_DTYPE)
    )

    lower_bound = _load_pair_parameter(
        lower_bound_ptr,
        lower_bound_row_offset,
        pair_offset,
        lower_bound_pair_stride,
        active,
        LOWER_BOUND_MODE,
        NEGATE_LOWER_BOUND,
        WORK_DTYPE,
    )
    slope = _load_pair_parameter(
        slope_ptr, slope_row_offset, pair_offset, slope_pair_stride, active, SLOPE_MODE, NEGATE_SLOPE, WORK_DTYPE
    )
    return first_chain, second_chain, delta_x, delta_y, delta_z, distance, lower_bound, slope


@triton.jit
def _accumulate_pair_parameter_grad(
    grad_ptr,
    energy_row,
    num_pairs,
    row_offset,
    pair_offset,
    pair_stride,
    grad,
    scalar_acc,
    pair_acc,
    row_acc,
    active,
    REDUCE: tl.constexpr,
    SINGLE_PAIR_TILE: tl.constexpr,
    COORDINATE_DTYPE: tl.constexpr,
):
    if REDUCE == 1:
        tl.store(grad_ptr + energy_row * num_pairs + pair_offset, grad.to(COORDINATE_DTYPE), active)
    elif REDUCE == 2:
        scalar_acc += tl.sum(grad, axis=0)
    elif REDUCE == 3:
        if SINGLE_PAIR_TILE:
            pair_acc += grad
        else:
            tl.atomic_add(grad_ptr + pair_offset, grad, mask=active, sem="relaxed")
    elif REDUCE == 4:
        row_acc += tl.sum(grad, axis=0)
    elif REDUCE == 5:
        tl.atomic_add(grad_ptr + row_offset + pair_offset * pair_stride, grad, mask=active, sem="relaxed")
    return scalar_acc, pair_acc, row_acc


@triton.jit(
    do_not_specialize=(
        "num_atoms",
        "storage_chains",
        "batches",
        "batch_stride_0",
        "coordinate_atom_stride",
        "coordinate_channel_stride",
        "atom_chain_stride",
        "atom_mask_stride",
        "BATCH_TAIL_SHAPE",
        "BATCH_STRIDES",
        "program_start",
    )
)
def _accumulate_chain_centers(
    coordinates_ptr,
    atom_chain_ptr,
    atom_mask_ptr,
    centers_ptr,
    counts_ptr,
    num_atoms,
    storage_chains,
    batches,
    batch_stride_0,
    coordinate_atom_stride,
    coordinate_channel_stride,
    atom_chain_stride,
    atom_mask_stride,
    BATCH_TAIL_SHAPE,
    BATCH_STRIDES,
    BATCH_RANK: tl.constexpr,
    BATCH_CONTIGUOUS: tl.constexpr,
    WRITE_COUNTS: tl.constexpr,
    NEGATE_COORDINATES: tl.constexpr,
    NEGATE_ATOM_CHAIN: tl.constexpr,
    DOUBLE: tl.constexpr,
    BLOCK_ATOMS: tl.constexpr,
    program_start=None,
):
    program = paged_program_id(program_start)
    # Interleave batches to reuse the shared atom metadata and spread
    # concurrent updates across distinct sets of chain accumulators.
    batch_index = program % batches
    atom_tile = program // batches

    lanes = tl.arange(0, BLOCK_ATOMS).to(tl.int64)
    atom_index = atom_tile * BLOCK_ATOMS + lanes
    in_bounds = atom_index < num_atoms
    retained = tl.load(atom_mask_ptr + atom_index * atom_mask_stride, in_bounds, False).to(tl.int1)
    active = in_bounds & retained

    raw_chain = tl.load(atom_chain_ptr + atom_index * atom_chain_stride, active, 0).to(tl.int64)
    if NEGATE_ATOM_CHAIN:
        raw_chain = -raw_chain
    chain_index = tl.minimum(tl.maximum(raw_chain, 0), storage_chains - 1)

    if BATCH_CONTIGUOUS:
        batch_offset = batch_index * batch_stride_0
    else:
        batch_offset = _decode_row_offset(batch_index, BATCH_TAIL_SHAPE, BATCH_STRIDES, BATCH_RANK)

    atom_offset = batch_offset + atom_index * coordinate_atom_stride
    raw_x = tl.load(coordinates_ptr + atom_offset, active, 0.0)
    raw_y = tl.load(coordinates_ptr + atom_offset + coordinate_channel_stride, active, 0.0)
    raw_z = tl.load(coordinates_ptr + atom_offset + 2 * coordinate_channel_stride, active, 0.0)
    if NEGATE_COORDINATES:
        raw_x = tl.where(active, negate_float_bits(raw_x), 0.0)
        raw_y = tl.where(active, negate_float_bits(raw_y), 0.0)
        raw_z = tl.where(active, negate_float_bits(raw_z), 0.0)

    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    x = raw_x.to(work)
    y = raw_y.to(work)
    z = raw_z.to(work)

    batch_centers_ptr = centers_ptr + batch_index * (storage_chains * 3)

    min_chain = tl.min(tl.where(active, chain_index, storage_chains), axis=0)
    max_chain = tl.max(tl.where(active, chain_index, -1), axis=0)
    if min_chain == max_chain:
        destination = batch_centers_ptr + min_chain * 3
        tl.atomic_add(destination, tl.sum(x, axis=0), sem="relaxed")
        tl.atomic_add(destination + 1, tl.sum(y, axis=0), sem="relaxed")
        tl.atomic_add(destination + 2, tl.sum(z, axis=0), sem="relaxed")
        if WRITE_COUNTS and batch_index == 0:
            tl.atomic_add(counts_ptr + min_chain, tl.sum(active.to(tl.int32), axis=0).to(tl.int64), sem="relaxed")
        return

    num_tile_warps: tl.constexpr = BLOCK_ATOMS // 32
    active_2d = tl.reshape(active, (num_tile_warps, 32))
    chain_2d = tl.reshape(chain_index, (num_tile_warps, 32))
    x_2d = tl.reshape(x, (num_tile_warps, 32))
    y_2d = tl.reshape(y, (num_tile_warps, 32))
    z_2d = tl.reshape(z, (num_tile_warps, 32))

    warp_min_chain = tl.min(tl.where(active_2d, chain_2d, storage_chains), axis=1)
    warp_max_chain = tl.max(tl.where(active_2d, chain_2d, -1), axis=1)
    warp_uniform = warp_min_chain == warp_max_chain

    warp_x = tl.sum(x_2d, axis=1)
    warp_y = tl.sum(y_2d, axis=1)
    warp_z = tl.sum(z_2d, axis=1)

    warp_lane = tl.arange(0, 32)[None, :]
    emit = (warp_uniform[:, None] & (warp_lane == 0)) | ((~warp_uniform[:, None]) & active_2d)
    emit_chain = tl.where(warp_uniform[:, None], warp_min_chain[:, None], chain_2d)
    emit_x = tl.where(warp_uniform[:, None], warp_x[:, None], x_2d)
    emit_y = tl.where(warp_uniform[:, None], warp_y[:, None], y_2d)
    emit_z = tl.where(warp_uniform[:, None], warp_z[:, None], z_2d)

    destination_2d = batch_centers_ptr + emit_chain * 3
    tl.atomic_add(destination_2d, emit_x, mask=emit, sem="relaxed")
    tl.atomic_add(destination_2d + 1, emit_y, mask=emit, sem="relaxed")
    tl.atomic_add(destination_2d + 2, emit_z, mask=emit, sem="relaxed")
    if WRITE_COUNTS and batch_index == 0:
        warp_count = tl.sum(active_2d.to(tl.int32), axis=1).to(tl.int64)
        emit_count = tl.where(warp_uniform[:, None], warp_count[:, None], tl.full(chain_2d.shape, 1, tl.int64))
        tl.atomic_add(counts_ptr + emit_chain, emit_count, mask=emit, sem="relaxed")


@triton.jit(
    do_not_specialize=(
        "energy_rows",
        "num_pairs",
        "pair_shards",
        "storage_chains",
        "pair_row_stride",
        "pair_column_stride",
        "centers_batch_stride",
        "centers_chain_stride",
        "centers_channel_stride",
        "counts_stride",
        "lower_bound_row_stride",
        "lower_bound_pair_stride",
        "slope_row_stride",
        "slope_pair_stride",
        "ENERGY_TAIL_SHAPE",
        "BATCH_BROADCAST_STRIDES",
        "LOWER_BOUND_BROADCAST_STRIDES",
        "SLOPE_BROADCAST_STRIDES",
        "program_start",
    )
)
def _chain_pair_forward(
    centers_ptr,
    counts_ptr,
    chain_pair_index_ptr,
    lower_bound_ptr,
    slope_ptr,
    energy_ptr,
    center_gradient_ptr,
    energy_rows,
    num_pairs,
    pair_shards,
    storage_chains,
    pair_row_stride,
    pair_column_stride,
    centers_batch_stride,
    centers_chain_stride,
    centers_channel_stride,
    counts_stride,
    lower_bound_row_stride,
    lower_bound_pair_stride,
    slope_row_stride,
    slope_pair_stride,
    ENERGY_TAIL_SHAPE,
    BATCH_BROADCAST_STRIDES,
    LOWER_BOUND_BROADCAST_STRIDES,
    SLOPE_BROADCAST_STRIDES,
    ENERGY_RANK: tl.constexpr,
    IDENTITY_BATCH: tl.constexpr,
    SINGLE_PAIR: tl.constexpr,
    LOWER_BOUND_MODE: tl.constexpr,
    SLOPE_MODE: tl.constexpr,
    NEGATE_CHAIN_PAIR_INDEX: tl.constexpr,
    NEGATE_LOWER_BOUND: tl.constexpr,
    NEGATE_SLOPE: tl.constexpr,
    COMPUTE_GRADIENT: tl.constexpr,
    DOUBLE: tl.constexpr,
    BLOCK_PAIRS: tl.constexpr,
    program_start=None,
):
    program = paged_program_id(program_start)
    energy_row = program // pair_shards
    shard = program % pair_shards
    if energy_row >= energy_rows:
        return

    coordinate_dtype: tl.constexpr = lower_bound_ptr.dtype.element_ty
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32

    if IDENTITY_BATCH:
        batch_index = energy_row
    else:
        batch_index = _decode_row_offset(energy_row, ENERGY_TAIL_SHAPE, BATCH_BROADCAST_STRIDES, ENERGY_RANK)

    lower_bound_row_offset = (
        energy_row * lower_bound_row_stride
        if LOWER_BOUND_MODE == 2
        else (
            _decode_row_offset(energy_row, ENERGY_TAIL_SHAPE, LOWER_BOUND_BROADCAST_STRIDES, ENERGY_RANK)
            if LOWER_BOUND_MODE == 3
            else tl.cast(0, tl.int64)
        )
    )
    slope_row_offset = (
        energy_row * slope_row_stride
        if SLOPE_MODE == 2
        else (
            _decode_row_offset(energy_row, ENERGY_TAIL_SHAPE, SLOPE_BROADCAST_STRIDES, ENERGY_RANK)
            if SLOPE_MODE == 3
            else tl.cast(0, tl.int64)
        )
    )

    accumulated_energy = tl.full((), 0.0, work)
    pair_lanes = tl.arange(0, BLOCK_PAIRS).to(tl.int64)

    for pair_start in range(shard * BLOCK_PAIRS, num_pairs, pair_shards * BLOCK_PAIRS):
        pair_offset = pair_start + pair_lanes
        active = pair_offset < num_pairs

        first_chain, second_chain, delta_x, delta_y, delta_z, distance, lower_bound, slope = _evaluate_pair_geometry(
            centers_ptr,
            counts_ptr,
            chain_pair_index_ptr,
            lower_bound_ptr,
            slope_ptr,
            batch_index,
            pair_offset,
            storage_chains,
            pair_row_stride,
            pair_column_stride,
            centers_batch_stride,
            centers_chain_stride,
            centers_channel_stride,
            counts_stride,
            lower_bound_row_offset,
            lower_bound_pair_stride,
            slope_row_offset,
            slope_pair_stride,
            active,
            SINGLE_PAIR,
            LOWER_BOUND_MODE,
            SLOPE_MODE,
            False,
            NEGATE_CHAIN_PAIR_INDEX,
            NEGATE_LOWER_BOUND,
            NEGATE_SLOPE,
            coordinate_dtype,
            work,
            BLOCK_PAIRS,
        )

        below = active & (distance < lower_bound)
        difference = (lower_bound - distance).to(coordinate_dtype).to(work)
        pair_energy = tl.where(below, (slope * difference).to(coordinate_dtype).to(work), 0.0)
        accumulated_energy += tl.sum(pair_energy, axis=0)

        if COMPUTE_GRADIENT:
            positive = active & (distance > 0.0)
            denominator = tl.where(positive, distance, 1.0)
            unit_x = tl.where(positive, divide_rn(delta_x, denominator).to(coordinate_dtype).to(work), 0.0)
            unit_y = tl.where(positive, divide_rn(delta_y, denominator).to(coordinate_dtype).to(work), 0.0)
            unit_z = tl.where(positive, divide_rn(delta_z, denominator).to(coordinate_dtype).to(work), 0.0)

            derivative = tl.where(below, -slope, 0.0)
            force_x = (derivative * unit_x).to(coordinate_dtype).to(work)
            force_y = (derivative * unit_y).to(coordinate_dtype).to(work)
            force_z = (derivative * unit_z).to(coordinate_dtype).to(work)

            batch_center_gradient_ptr = center_gradient_ptr + batch_index * (storage_chains * 3)
            _atomic_add_chain_forces(
                batch_center_gradient_ptr, first_chain, force_x, force_y, force_z, active, BLOCK_PAIRS
            )
            _atomic_add_chain_forces(
                batch_center_gradient_ptr, second_chain, -force_x, -force_y, -force_z, active, BLOCK_PAIRS
            )

    tl.store(energy_ptr + program, accumulated_energy)


@triton.jit(
    do_not_specialize=(
        "energy_rows",
        "num_pairs",
        "pair_shards",
        "storage_chains",
        "pair_row_stride",
        "pair_column_stride",
        "centers_batch_stride",
        "centers_chain_stride",
        "centers_channel_stride",
        "counts_stride",
        "lower_bound_row_stride",
        "lower_bound_pair_stride",
        "slope_row_stride",
        "slope_pair_stride",
        "upstream_energy_row_stride",
        "grad_lower_bound_pair_stride",
        "grad_slope_pair_stride",
        "ENERGY_TAIL_SHAPE",
        "BATCH_BROADCAST_STRIDES",
        "LOWER_BOUND_BROADCAST_STRIDES",
        "SLOPE_BROADCAST_STRIDES",
        "UPSTREAM_ENERGY_BROADCAST_STRIDES",
        "GRAD_LOWER_BOUND_BROADCAST_STRIDES",
        "GRAD_SLOPE_BROADCAST_STRIDES",
    )
)
def _chain_pair_backward(
    centers_ptr,
    counts_ptr,
    chain_pair_index_ptr,
    lower_bound_ptr,
    slope_ptr,
    upstream_energy_ptr,
    upstream_centers_ptr,
    grad_centers_ptr,
    grad_lower_bound_ptr,
    grad_slope_ptr,
    energy_rows,
    num_pairs,
    pair_shards,
    storage_chains,
    pair_row_stride,
    pair_column_stride,
    centers_batch_stride,
    centers_chain_stride,
    centers_channel_stride,
    counts_stride,
    lower_bound_row_stride,
    lower_bound_pair_stride,
    slope_row_stride,
    slope_pair_stride,
    upstream_energy_row_stride,
    grad_lower_bound_pair_stride,
    grad_slope_pair_stride,
    ENERGY_TAIL_SHAPE,
    BATCH_BROADCAST_STRIDES,
    LOWER_BOUND_BROADCAST_STRIDES,
    SLOPE_BROADCAST_STRIDES,
    UPSTREAM_ENERGY_BROADCAST_STRIDES,
    GRAD_LOWER_BOUND_BROADCAST_STRIDES,
    GRAD_SLOPE_BROADCAST_STRIDES,
    ENERGY_RANK: tl.constexpr,
    IDENTITY_BATCH: tl.constexpr,
    SINGLE_PAIR: tl.constexpr,
    SINGLE_PAIR_TILE: tl.constexpr,
    LOWER_BOUND_MODE: tl.constexpr,
    SLOPE_MODE: tl.constexpr,
    UPSTREAM_ENERGY_MODE: tl.constexpr,
    REDUCE_LOWER_BOUND: tl.constexpr,
    REDUCE_SLOPE: tl.constexpr,
    NEED_COORDINATES: tl.constexpr,
    HAS_UPSTREAM_ENERGY: tl.constexpr,
    HAS_UPSTREAM_ATOM_GRADIENT: tl.constexpr,
    NEGATE_CENTERS: tl.constexpr,
    NEGATE_CHAIN_PAIR_INDEX: tl.constexpr,
    NEGATE_LOWER_BOUND: tl.constexpr,
    NEGATE_SLOPE: tl.constexpr,
    NEGATE_UPSTREAM_ENERGY: tl.constexpr,
    DOUBLE: tl.constexpr,
    BLOCK_PAIRS: tl.constexpr,
):
    program = tl.program_id(0).to(tl.int64)
    shard = program % pair_shards
    step = tl.num_programs(0).to(tl.int64) // pair_shards
    coordinate_dtype: tl.constexpr = lower_bound_ptr.dtype.element_ty
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32

    pair_lanes = tl.arange(0, BLOCK_PAIRS).to(tl.int64)
    accumulated_scalar_lower_bound = tl.full((), 0.0, work)
    accumulated_scalar_slope = tl.full((), 0.0, work)
    accumulated_pair_lower_bound = tl.zeros([BLOCK_PAIRS], dtype=work)
    accumulated_pair_slope = tl.zeros([BLOCK_PAIRS], dtype=work)

    for energy_row in range(program // pair_shards, energy_rows, step):
        if IDENTITY_BATCH:
            batch_index = energy_row
        else:
            batch_index = _decode_row_offset(energy_row, ENERGY_TAIL_SHAPE, BATCH_BROADCAST_STRIDES, ENERGY_RANK)

        lower_bound_row_offset = (
            energy_row * lower_bound_row_stride
            if LOWER_BOUND_MODE == 2
            else (
                _decode_row_offset(energy_row, ENERGY_TAIL_SHAPE, LOWER_BOUND_BROADCAST_STRIDES, ENERGY_RANK)
                if LOWER_BOUND_MODE == 3
                else tl.cast(0, tl.int64)
            )
        )
        slope_row_offset = (
            energy_row * slope_row_stride
            if SLOPE_MODE == 2
            else (
                _decode_row_offset(energy_row, ENERGY_TAIL_SHAPE, SLOPE_BROADCAST_STRIDES, ENERGY_RANK)
                if SLOPE_MODE == 3
                else tl.cast(0, tl.int64)
            )
        )

        if HAS_UPSTREAM_ENERGY:
            if UPSTREAM_ENERGY_MODE == 0:
                raw_upstream_energy = tl.load(upstream_energy_ptr)
            elif UPSTREAM_ENERGY_MODE == 1:
                raw_upstream_energy = tl.load(upstream_energy_ptr + energy_row * upstream_energy_row_stride)
            else:
                upstream_offset = _decode_row_offset(
                    energy_row, ENERGY_TAIL_SHAPE, UPSTREAM_ENERGY_BROADCAST_STRIDES, ENERGY_RANK
                )
                raw_upstream_energy = tl.load(upstream_energy_ptr + upstream_offset)
            if NEGATE_UPSTREAM_ENERGY:
                raw_upstream_energy = negate_float_bits(raw_upstream_energy)
            upstream_energy = raw_upstream_energy.to(work)
        else:
            upstream_energy = tl.cast(0.0, work)

        grad_lower_bound_row_offset = (
            _decode_row_offset(energy_row, ENERGY_TAIL_SHAPE, GRAD_LOWER_BOUND_BROADCAST_STRIDES, ENERGY_RANK)
            if (REDUCE_LOWER_BOUND == 4 or REDUCE_LOWER_BOUND == 5)
            else tl.cast(0, tl.int64)
        )
        grad_slope_row_offset = (
            _decode_row_offset(energy_row, ENERGY_TAIL_SHAPE, GRAD_SLOPE_BROADCAST_STRIDES, ENERGY_RANK)
            if (REDUCE_SLOPE == 4 or REDUCE_SLOPE == 5)
            else tl.cast(0, tl.int64)
        )
        row_grad_lower_bound = tl.full((), 0.0, work)
        row_grad_slope = tl.full((), 0.0, work)

        for pair_start in range(shard * BLOCK_PAIRS, num_pairs, pair_shards * BLOCK_PAIRS):
            pair_offset = pair_start + pair_lanes
            active = pair_offset < num_pairs

            first_chain, second_chain, delta_x, delta_y, delta_z, distance, lower_bound, slope = (
                _evaluate_pair_geometry(
                    centers_ptr,
                    counts_ptr,
                    chain_pair_index_ptr,
                    lower_bound_ptr,
                    slope_ptr,
                    batch_index,
                    pair_offset,
                    storage_chains,
                    pair_row_stride,
                    pair_column_stride,
                    centers_batch_stride,
                    centers_chain_stride,
                    centers_channel_stride,
                    counts_stride,
                    lower_bound_row_offset,
                    lower_bound_pair_stride,
                    slope_row_offset,
                    slope_pair_stride,
                    active,
                    SINGLE_PAIR,
                    LOWER_BOUND_MODE,
                    SLOPE_MODE,
                    NEGATE_CENTERS,
                    NEGATE_CHAIN_PAIR_INDEX,
                    NEGATE_LOWER_BOUND,
                    NEGATE_SLOPE,
                    coordinate_dtype,
                    work,
                    BLOCK_PAIRS,
                )
            )

            below = active & (distance < lower_bound)
            positive = active & (distance > 0.0)
            denominator = tl.where(positive, distance, 1.0)
            unit_x = tl.where(positive, divide_rn(delta_x, denominator).to(coordinate_dtype).to(work), 0.0)
            unit_y = tl.where(positive, divide_rn(delta_y, denominator).to(coordinate_dtype).to(work), 0.0)
            unit_z = tl.where(positive, divide_rn(delta_z, denominator).to(coordinate_dtype).to(work), 0.0)

            grad_lower_bound = tl.zeros([BLOCK_PAIRS], dtype=work)
            grad_slope = tl.zeros([BLOCK_PAIRS], dtype=work)
            force_x = tl.zeros([BLOCK_PAIRS], dtype=work)
            force_y = tl.zeros([BLOCK_PAIRS], dtype=work)
            force_z = tl.zeros([BLOCK_PAIRS], dtype=work)

            if HAS_UPSTREAM_ENERGY:
                if REDUCE_SLOPE != 0:
                    difference = (lower_bound - distance).to(coordinate_dtype).to(work)
                    grad_slope = tl.where(below, (upstream_energy * difference).to(coordinate_dtype).to(work), 0.0)
                grad_difference = (
                    (upstream_energy * slope).to(coordinate_dtype).to(work)
                    if (REDUCE_LOWER_BOUND != 0 or NEED_COORDINATES)
                    else tl.zeros([BLOCK_PAIRS], dtype=work)
                )
                if REDUCE_LOWER_BOUND != 0:
                    grad_lower_bound = tl.where(below, grad_difference, 0.0)
                if NEED_COORDINATES:
                    grad_distance = tl.where(below, -grad_difference, 0.0)
                    force_x = (grad_distance * unit_x).to(coordinate_dtype).to(work)
                    force_y = (grad_distance * unit_y).to(coordinate_dtype).to(work)
                    force_z = (grad_distance * unit_z).to(coordinate_dtype).to(work)

            if HAS_UPSTREAM_ATOM_GRADIENT:
                first_count = tl.maximum(tl.load(counts_ptr + first_chain * counts_stride, active, 1), 1).to(work)
                second_count = tl.maximum(tl.load(counts_ptr + second_chain * counts_stride, active, 1), 1).to(work)
                batch_upstream_centers_ptr = upstream_centers_ptr + batch_index * (storage_chains * 3)
                first_upstream_x = divide_rn(
                    tl.load(batch_upstream_centers_ptr + first_chain * 3, active, 0.0), first_count
                )
                first_upstream_y = divide_rn(
                    tl.load(batch_upstream_centers_ptr + first_chain * 3 + 1, active, 0.0), first_count
                )
                first_upstream_z = divide_rn(
                    tl.load(batch_upstream_centers_ptr + first_chain * 3 + 2, active, 0.0), first_count
                )
                second_upstream_x = divide_rn(
                    tl.load(batch_upstream_centers_ptr + second_chain * 3, active, 0.0), second_count
                )
                second_upstream_y = divide_rn(
                    tl.load(batch_upstream_centers_ptr + second_chain * 3 + 1, active, 0.0), second_count
                )
                second_upstream_z = divide_rn(
                    tl.load(batch_upstream_centers_ptr + second_chain * 3 + 2, active, 0.0), second_count
                )
                upstream_delta_x = first_upstream_x - second_upstream_x
                upstream_delta_y = first_upstream_y - second_upstream_y
                upstream_delta_z = first_upstream_z - second_upstream_z
                projection = upstream_delta_x * unit_x + upstream_delta_y * unit_y + upstream_delta_z * unit_z
                if REDUCE_SLOPE != 0:
                    grad_slope += tl.where(below, -projection.to(coordinate_dtype).to(work), 0.0)
                if NEED_COORDINATES:
                    forward_derivative = tl.where(below, -slope, 0.0)
                    curvature_scale = tl.where(positive, divide_rn(forward_derivative, denominator), 0.0)
                    force_x += (
                        (curvature_scale * (upstream_delta_x - projection * unit_x)).to(coordinate_dtype).to(work)
                    )
                    force_y += (
                        (curvature_scale * (upstream_delta_y - projection * unit_y)).to(coordinate_dtype).to(work)
                    )
                    force_z += (
                        (curvature_scale * (upstream_delta_z - projection * unit_z)).to(coordinate_dtype).to(work)
                    )

            if NEED_COORDINATES:
                batch_grad_centers_ptr = grad_centers_ptr + batch_index * (storage_chains * 3)
                _atomic_add_chain_forces(
                    batch_grad_centers_ptr, first_chain, force_x, force_y, force_z, active, BLOCK_PAIRS
                )
                _atomic_add_chain_forces(
                    batch_grad_centers_ptr, second_chain, -force_x, -force_y, -force_z, active, BLOCK_PAIRS
                )

            accumulated_scalar_lower_bound, accumulated_pair_lower_bound, row_grad_lower_bound = (
                _accumulate_pair_parameter_grad(
                    grad_lower_bound_ptr,
                    energy_row,
                    num_pairs,
                    grad_lower_bound_row_offset,
                    pair_offset,
                    grad_lower_bound_pair_stride,
                    grad_lower_bound,
                    accumulated_scalar_lower_bound,
                    accumulated_pair_lower_bound,
                    row_grad_lower_bound,
                    active,
                    REDUCE_LOWER_BOUND,
                    SINGLE_PAIR_TILE,
                    coordinate_dtype,
                )
            )
            accumulated_scalar_slope, accumulated_pair_slope, row_grad_slope = _accumulate_pair_parameter_grad(
                grad_slope_ptr,
                energy_row,
                num_pairs,
                grad_slope_row_offset,
                pair_offset,
                grad_slope_pair_stride,
                grad_slope,
                accumulated_scalar_slope,
                accumulated_pair_slope,
                row_grad_slope,
                active,
                REDUCE_SLOPE,
                SINGLE_PAIR_TILE,
                coordinate_dtype,
            )

        if REDUCE_LOWER_BOUND == 4:
            tl.atomic_add(grad_lower_bound_ptr + grad_lower_bound_row_offset, row_grad_lower_bound, sem="relaxed")
        if REDUCE_SLOPE == 4:
            tl.atomic_add(grad_slope_ptr + grad_slope_row_offset, row_grad_slope, sem="relaxed")

    if REDUCE_LOWER_BOUND == 2:
        tl.atomic_add(grad_lower_bound_ptr, accumulated_scalar_lower_bound, sem="relaxed")
    elif REDUCE_LOWER_BOUND == 3 and SINGLE_PAIR_TILE:
        tl.atomic_add(
            grad_lower_bound_ptr + pair_lanes, accumulated_pair_lower_bound, mask=pair_lanes < num_pairs, sem="relaxed"
        )

    if REDUCE_SLOPE == 2:
        tl.atomic_add(grad_slope_ptr, accumulated_scalar_slope, sem="relaxed")
    elif REDUCE_SLOPE == 3 and SINGLE_PAIR_TILE:
        tl.atomic_add(grad_slope_ptr + pair_lanes, accumulated_pair_slope, mask=pair_lanes < num_pairs, sem="relaxed")


@triton.jit(
    do_not_specialize=(
        "num_atoms",
        "storage_chains",
        "scatter_tiles",
        "atom_chain_stride",
        "atom_mask_stride",
        "counts_stride",
        "program_start",
    )
)
def _scatter_chain_forces(
    center_gradient_ptr,
    counts_ptr,
    atom_chain_ptr,
    atom_mask_ptr,
    atom_gradient_ptr,
    num_atoms,
    storage_chains,
    scatter_tiles,
    atom_chain_stride,
    atom_mask_stride,
    counts_stride,
    NEGATE_ATOM_CHAIN: tl.constexpr,
    DOUBLE: tl.constexpr,
    BLOCK_SCATTER: tl.constexpr,
    program_start=None,
):
    program = paged_program_id(program_start)
    batch_index = program // scatter_tiles
    scatter_tile = program % scatter_tiles

    atom_index = scatter_tile * BLOCK_SCATTER + tl.arange(0, BLOCK_SCATTER).to(tl.int64)
    in_bounds = atom_index < num_atoms

    retained = tl.load(atom_mask_ptr + atom_index * atom_mask_stride, in_bounds, False).to(tl.int1)
    active = in_bounds & retained

    chain_index = tl.load(atom_chain_ptr + atom_index * atom_chain_stride, active, 0).to(tl.int64)
    if NEGATE_ATOM_CHAIN:
        chain_index = -chain_index
    chain_index = tl.minimum(tl.maximum(chain_index, 0), storage_chains - 1)

    coordinate_dtype: tl.constexpr = atom_gradient_ptr.dtype.element_ty
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32

    count = tl.maximum(tl.load(counts_ptr + chain_index * counts_stride, active, 1), 1).to(work)
    lane = tl.arange(0, 32)[None, :]
    warp = tl.arange(0, BLOCK_SCATTER // 32)[:, None]
    shape: tl.constexpr = (BLOCK_SCATTER // 32, 32)
    chain = tl.reshape(tl.where(active, chain_index, -1), shape)
    counts = tl.reshape(count, shape)
    tile_start = scatter_tile * BLOCK_SCATTER
    source = center_gradient_ptr + batch_index * storage_chains * 3
    destination = atom_gradient_ptr + (batch_index * num_atoms + tile_start) * 3

    # Each group of 32 atoms writes three consecutive runs of 32 components.
    # Shuffle the shared index and denominator into the component lanes.
    for part in tl.static_range(3):
        slot = lane + part * 32
        atom_lane = tl.broadcast_to(slot // 3, shape)
        owner = tl.gather(chain, atom_lane, axis=1)
        denominator = tl.gather(counts, atom_lane, axis=1)
        force = tl.load(source + owner * 3 + slot % 3, owner >= 0, 0.0)
        center_force = force.to(coordinate_dtype).to(work)
        atom_force = divide_rn(center_force, denominator).to(coordinate_dtype)
        in_tile = tile_start + warp * 32 + atom_lane < num_atoms
        tl.store(destination + warp * 96 + slot, atom_force, in_tile)
