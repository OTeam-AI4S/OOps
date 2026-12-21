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

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from oops.core.triton import divide_rn, negate_float_bits, paged_program_id

from .kernel import _decode_scalar_row_offset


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
    if BLOCK_PAIRS >= 32:
        groups: tl.constexpr = BLOCK_PAIRS // 32
        lane = tl.arange(0, 32)[None, :]
        chain_2d = tl.reshape(chain, (groups, 32))
        active_2d = tl.reshape(active, (groups, 32))
        fx_2d = tl.reshape(force_x, (groups, 32))
        fy_2d = tl.reshape(force_y, (groups, 32))
        fz_2d = tl.reshape(force_z, (groups, 32))

        head_lane = tl.min(tl.where(active_2d, lane, 31), axis=1)[:, None]
        tail_lane = tl.max(tl.where(active_2d, lane, 0), axis=1)[:, None]
        head_chain = tl.sum(tl.where(lane == head_lane, chain_2d, 0), axis=1)[:, None]
        tail_chain = tl.sum(tl.where(lane == tail_lane, chain_2d, 0), axis=1)[:, None]

        match_head = active_2d & (chain_2d == head_chain)
        match_tail = active_2d & (~match_head) & (chain_2d == tail_chain)
        has_head = tl.sum(match_head.to(tl.int32), axis=1)[:, None] > 0
        has_tail = tl.sum(match_tail.to(tl.int32), axis=1)[:, None] > 0
        lead_head = has_head & (lane == head_lane)
        lead_tail = has_tail & (lane == tail_lane)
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
        destination = batch_grad_ptr + chain_2d * 3
        tl.atomic_add(destination, emit_fx, mask=emit)
        tl.atomic_add(destination + 1, emit_fy, mask=emit)
        tl.atomic_add(destination + 2, emit_fz, mask=emit)
    else:
        destination = batch_grad_ptr + chain * 3
        tl.atomic_add(destination, force_x, mask=active)
        tl.atomic_add(destination + 1, force_y, mask=active)
        tl.atomic_add(destination + 2, force_z, mask=active)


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
            tl.atomic_add(grad_ptr + pair_offset, grad, mask=active)
    elif REDUCE == 4:
        row_acc += tl.sum(grad, axis=0)
    elif REDUCE == 5:
        tl.atomic_add(grad_ptr + row_offset + pair_offset * pair_stride, grad, mask=active)
    return scalar_acc, pair_acc, row_acc


@triton.jit(
    do_not_specialize=(
        "num_atoms",
        "storage_chains",
        "atom_tiles",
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
    atom_tiles,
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
    batch_index = program // atom_tiles
    atom_tile = program % atom_tiles

    lanes = tl.arange(0, BLOCK_ATOMS).to(tl.int64)
    atom_index = atom_tile * BLOCK_ATOMS + lanes
    in_bounds = atom_index < num_atoms
    retained = tl.load(atom_mask_ptr + atom_index * atom_mask_stride, in_bounds, False).to(tl.int1)
    active = in_bounds & retained

    total_active = tl.sum(active.to(tl.int32), axis=0)
    if total_active == 0:
        return

    raw_chain = tl.load(atom_chain_ptr + atom_index * atom_chain_stride, active, 0).to(tl.int64)
    if NEGATE_ATOM_CHAIN:
        raw_chain = -raw_chain
    chain_index = tl.minimum(tl.maximum(raw_chain, 0), storage_chains - 1)

    if BATCH_CONTIGUOUS:
        batch_offset = batch_index * batch_stride_0
    else:
        batch_offset = _decode_scalar_row_offset(batch_index, BATCH_TAIL_SHAPE, BATCH_STRIDES, BATCH_RANK)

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
        tl.atomic_add(destination, tl.sum(x, axis=0))
        tl.atomic_add(destination + 1, tl.sum(y, axis=0))
        tl.atomic_add(destination + 2, tl.sum(z, axis=0))
        if WRITE_COUNTS and batch_index == 0:
            tl.atomic_add(counts_ptr + min_chain, total_active.to(tl.int64))
        return

    num_tile_warps: tl.constexpr = BLOCK_ATOMS // 32
    active_2d = tl.reshape(active, (num_tile_warps, 32))
    chain_2d = tl.reshape(chain_index, (num_tile_warps, 32))
    x_2d = tl.reshape(x, (num_tile_warps, 32))
    y_2d = tl.reshape(y, (num_tile_warps, 32))
    z_2d = tl.reshape(z, (num_tile_warps, 32))

    warp_count = tl.sum(active_2d.to(tl.int64), axis=1)
    warp_min_chain = tl.min(tl.where(active_2d, chain_2d, storage_chains), axis=1)
    warp_max_chain = tl.max(tl.where(active_2d, chain_2d, -1), axis=1)
    warp_uniform = (warp_count > 0) & (warp_min_chain == warp_max_chain)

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
    tl.atomic_add(destination_2d, emit_x, mask=emit)
    tl.atomic_add(destination_2d + 1, emit_y, mask=emit)
    tl.atomic_add(destination_2d + 2, emit_z, mask=emit)
    if WRITE_COUNTS and batch_index == 0:
        emit_count = tl.where(warp_uniform[:, None], warp_count[:, None], tl.full(chain_2d.shape, 1, tl.int64))
        tl.atomic_add(counts_ptr + emit_chain, emit_count, mask=emit)


@triton.jit(
    do_not_specialize=(
        "energy_rows",
        "num_pairs",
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
    energy_row = paged_program_id(program_start)
    if energy_row >= energy_rows:
        return

    coordinate_dtype: tl.constexpr = energy_ptr.dtype.element_ty
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32

    if IDENTITY_BATCH:
        batch_index = energy_row
    else:
        batch_index = _decode_scalar_row_offset(energy_row, ENERGY_TAIL_SHAPE, BATCH_BROADCAST_STRIDES, ENERGY_RANK)

    lower_bound_row_offset = (
        energy_row * lower_bound_row_stride
        if LOWER_BOUND_MODE == 2
        else (
            _decode_scalar_row_offset(energy_row, ENERGY_TAIL_SHAPE, LOWER_BOUND_BROADCAST_STRIDES, ENERGY_RANK)
            if LOWER_BOUND_MODE == 3
            else tl.cast(0, tl.int64)
        )
    )
    slope_row_offset = (
        energy_row * slope_row_stride
        if SLOPE_MODE == 2
        else (
            _decode_scalar_row_offset(energy_row, ENERGY_TAIL_SHAPE, SLOPE_BROADCAST_STRIDES, ENERGY_RANK)
            if SLOPE_MODE == 3
            else tl.cast(0, tl.int64)
        )
    )

    accumulated_energy = tl.full((), 0.0, work)
    pair_lanes = tl.arange(0, BLOCK_PAIRS).to(tl.int64)

    for pair_start in range(0, num_pairs, BLOCK_PAIRS):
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

    tl.store(energy_ptr + energy_row, accumulated_energy.to(coordinate_dtype))


@triton.jit(
    do_not_specialize=(
        "energy_rows",
        "num_pairs",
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
    step = tl.num_programs(0).to(tl.int64)
    coordinate_dtype: tl.constexpr = lower_bound_ptr.dtype.element_ty
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32

    pair_lanes = tl.arange(0, BLOCK_PAIRS).to(tl.int64)
    accumulated_scalar_lower_bound = tl.full((), 0.0, work)
    accumulated_scalar_slope = tl.full((), 0.0, work)
    accumulated_pair_lower_bound = tl.zeros([BLOCK_PAIRS], dtype=work)
    accumulated_pair_slope = tl.zeros([BLOCK_PAIRS], dtype=work)

    for energy_row in range(program, energy_rows, step):
        if IDENTITY_BATCH:
            batch_index = energy_row
        else:
            batch_index = _decode_scalar_row_offset(energy_row, ENERGY_TAIL_SHAPE, BATCH_BROADCAST_STRIDES, ENERGY_RANK)

        lower_bound_row_offset = (
            energy_row * lower_bound_row_stride
            if LOWER_BOUND_MODE == 2
            else (
                _decode_scalar_row_offset(energy_row, ENERGY_TAIL_SHAPE, LOWER_BOUND_BROADCAST_STRIDES, ENERGY_RANK)
                if LOWER_BOUND_MODE == 3
                else tl.cast(0, tl.int64)
            )
        )
        slope_row_offset = (
            energy_row * slope_row_stride
            if SLOPE_MODE == 2
            else (
                _decode_scalar_row_offset(energy_row, ENERGY_TAIL_SHAPE, SLOPE_BROADCAST_STRIDES, ENERGY_RANK)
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
                upstream_offset = _decode_scalar_row_offset(
                    energy_row, ENERGY_TAIL_SHAPE, UPSTREAM_ENERGY_BROADCAST_STRIDES, ENERGY_RANK
                )
                raw_upstream_energy = tl.load(upstream_energy_ptr + upstream_offset)
            if NEGATE_UPSTREAM_ENERGY:
                raw_upstream_energy = negate_float_bits(raw_upstream_energy)
            upstream_energy = raw_upstream_energy.to(work)
        else:
            upstream_energy = tl.cast(0.0, work)

        grad_lower_bound_row_offset = (
            _decode_scalar_row_offset(energy_row, ENERGY_TAIL_SHAPE, GRAD_LOWER_BOUND_BROADCAST_STRIDES, ENERGY_RANK)
            if (REDUCE_LOWER_BOUND == 4 or REDUCE_LOWER_BOUND == 5)
            else tl.cast(0, tl.int64)
        )
        grad_slope_row_offset = (
            _decode_scalar_row_offset(energy_row, ENERGY_TAIL_SHAPE, GRAD_SLOPE_BROADCAST_STRIDES, ENERGY_RANK)
            if (REDUCE_SLOPE == 4 or REDUCE_SLOPE == 5)
            else tl.cast(0, tl.int64)
        )
        row_grad_lower_bound = tl.full((), 0.0, work)
        row_grad_slope = tl.full((), 0.0, work)

        for pair_start in range(0, num_pairs, BLOCK_PAIRS):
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
            tl.atomic_add(grad_lower_bound_ptr + grad_lower_bound_row_offset, row_grad_lower_bound)
        if REDUCE_SLOPE == 4:
            tl.atomic_add(grad_slope_ptr + grad_slope_row_offset, row_grad_slope)

    if REDUCE_LOWER_BOUND == 2:
        tl.atomic_add(grad_lower_bound_ptr, accumulated_scalar_lower_bound)
    elif REDUCE_LOWER_BOUND == 3 and SINGLE_PAIR_TILE:
        tl.atomic_add(grad_lower_bound_ptr + pair_lanes, accumulated_pair_lower_bound, mask=pair_lanes < num_pairs)

    if REDUCE_SLOPE == 2:
        tl.atomic_add(grad_slope_ptr, accumulated_scalar_slope)
    elif REDUCE_SLOPE == 3 and SINGLE_PAIR_TILE:
        tl.atomic_add(grad_slope_ptr + pair_lanes, accumulated_pair_slope, mask=pair_lanes < num_pairs)


@triton.jit(
    do_not_specialize=(
        "atom_coordinate_width",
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
    atom_coordinate_width,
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

    slot = scatter_tile * BLOCK_SCATTER + tl.arange(0, BLOCK_SCATTER).to(tl.int64)
    in_bounds = slot < atom_coordinate_width
    atom_index = slot // 3
    channel_index = slot % 3

    retained = tl.load(atom_mask_ptr + atom_index * atom_mask_stride, in_bounds, False).to(tl.int1)
    active = in_bounds & retained

    chain_index = tl.load(atom_chain_ptr + atom_index * atom_chain_stride, active, 0).to(tl.int64)
    if NEGATE_ATOM_CHAIN:
        chain_index = -chain_index
    chain_index = tl.minimum(tl.maximum(chain_index, 0), storage_chains - 1)

    coordinate_dtype: tl.constexpr = atom_gradient_ptr.dtype.element_ty
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32

    count = tl.maximum(tl.load(counts_ptr + chain_index * counts_stride, active, 1), 1).to(work)
    raw_center_force = tl.load(
        center_gradient_ptr + batch_index * (storage_chains * 3) + chain_index * 3 + channel_index, active, 0.0
    )
    center_force = raw_center_force.to(coordinate_dtype).to(work)
    atom_force = tl.where(active, divide_rn(center_force, count).to(coordinate_dtype), 0.0)
    tl.store(atom_gradient_ptr + batch_index * atom_coordinate_width + slot, atom_force, in_bounds)
