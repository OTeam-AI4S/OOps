# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from oops.core.triton import negate_float_bits, paged_program_id


@triton.jit
def _load_coordinates(
    coordinates,
    base,
    coordinate_stride,
    active,
    other,
    NEGATE: tl.constexpr,
    work: tl.constexpr,
):
    stride = tl.cast(coordinate_stride, tl.int64)
    x = tl.load(coordinates + base, active, other)
    y = tl.load(coordinates + base + stride, active, other)
    z = tl.load(coordinates + base + 2 * stride, active, other)
    if NEGATE:
        x = negate_float_bits(x)
        y = negate_float_bits(y)
        z = negate_float_bits(z)
    return x.to(work), y.to(work), z.to(work)


@triton.jit
def _pairwise_distance(row_x, row_y, row_z, column_x, column_y, column_z):
    delta_x = row_x[:, None] - column_x[None, :]
    delta_y = row_y[:, None] - column_y[None, :]
    delta_z = row_z[:, None] - column_z[None, :]
    # Preserve CUDA cdist's direct reduction order and IEEE round-to-nearest.
    return libdevice.sqrt_rn((delta_x * delta_x + delta_z * delta_z) + delta_y * delta_y)


@triton.jit
def _tile_coordinates(tile, atom_blocks):
    blocks = tl.cast(atom_blocks, tl.int64)
    is_odd = (blocks & 1) != 0
    width = tl.where(is_odd, blocks, blocks + 1)
    upper = tile // width
    column_index = tile % width
    row_odd = tl.where(upper <= column_index, upper, blocks - upper)
    column_odd = tl.where(upper <= column_index, column_index, blocks - 1 - column_index)
    row_even = tl.where(upper < column_index, upper, blocks - 1 - upper)
    column_even = tl.where(upper < column_index, column_index - 1, blocks - 1 - column_index)
    row_block = tl.where(is_odd, row_odd, row_even)
    column_block = tl.where(is_odd, column_odd, column_even)
    return row_block, column_block


@triton.jit
def _frame_offset(frame, shape, strides):
    offset = tl.zeros_like(frame)
    for axis in tl.static_range(len(shape) - 1, 0, -1):
        offset += (frame % shape[axis]) * strides[axis]
        frame //= shape[axis]
    if len(shape):
        offset += frame * strides[0]
    return offset


@triton.jit(
    do_not_specialize=(
        "num_atoms",
        "reference_row_stride",
        "reference_coordinate_stride",
    )
)
def _compute_reference_aabbs(
    reference,
    reference_bounds,
    block_active,
    num_atoms,
    reference_row_stride,
    reference_coordinate_stride,
    DOUBLE: tl.constexpr,
    NEGATE_REFERENCE: tl.constexpr,
    BLOCK_ATOMS: tl.constexpr,
    program_start=None,
):
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    atom_block = paged_program_id(program_start)
    atoms = atom_block * BLOCK_ATOMS + tl.arange(0, BLOCK_ATOMS).to(tl.int64)
    active = atoms < num_atoms
    row_stride = tl.cast(reference_row_stride, tl.int64)
    x, y, z = _load_coordinates(
        reference,
        atoms * row_stride,
        reference_coordinate_stride,
        active,
        float("nan"),
        NEGATE_REFERENCE,
        work,
    )
    infinity = float("inf")
    finite = (
        active
        & (x == x)
        & (y == y)
        & (z == z)
        & (tl.abs(x) < infinity)
        & (tl.abs(y) < infinity)
        & (tl.abs(z) < infinity)
    )
    any_finite = tl.max(finite.to(tl.int32), 0) != 0
    tl.store(block_active + atom_block, any_finite.to(tl.int8))
    if any_finite:
        bounds_base = atom_block * 6
        tl.store(reference_bounds + bounds_base, tl.min(tl.where(finite, x, infinity), 0))
        tl.store(reference_bounds + bounds_base + 1, tl.min(tl.where(finite, y, infinity), 0))
        tl.store(reference_bounds + bounds_base + 2, tl.min(tl.where(finite, z, infinity), 0))
        tl.store(reference_bounds + bounds_base + 3, tl.max(tl.where(finite, x, -infinity), 0))
        tl.store(reference_bounds + bounds_base + 4, tl.max(tl.where(finite, y, -infinity), 0))
        tl.store(reference_bounds + bounds_base + 5, tl.max(tl.where(finite, z, -infinity), 0))


@triton.jit(
    do_not_specialize=(
        "num_atoms",
        "atom_blocks",
        "num_frames",
        "cutoff_float32_bits",
        "cutoff_float64_low",
        "cutoff_float64_high",
        "reference_row_stride",
        "reference_coordinate_stride",
        "residue_index_stride",
        "predicted_row_stride",
        "predicted_coordinate_stride",
    )
)
def _count_contacts(
    reference,
    residue_index,
    reference_bounds,
    block_active,
    totals,
    predicted,
    num_atoms,
    atom_blocks,
    num_frames,
    cutoff_float32_bits,
    cutoff_float64_low,
    cutoff_float64_high,
    reference_row_stride,
    reference_coordinate_stride,
    residue_index_stride,
    predicted_row_stride,
    predicted_coordinate_stride,
    frame_shape,
    frame_strides,
    THRESHOLDS: tl.constexpr,
    DOUBLE: tl.constexpr,
    NEGATE_REFERENCE: tl.constexpr,
    NEGATE_PREDICTED: tl.constexpr,
    BLOCK_ATOMS: tl.constexpr,
    GROUP_COLUMNS: tl.constexpr,
    program_start=None,
):
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    tile = paged_program_id(program_start)
    # Decode an upper triangle of groups. Each program owns one row
    # of a group pair and tests its column bounds together.
    groups = tl.cdiv(tl.cast(atom_blocks, tl.int64), GROUP_COLUMNS)
    row_group, column_group = _tile_coordinates(tile // GROUP_COLUMNS, groups)
    row_block = row_group * GROUP_COLUMNS + tile % GROUP_COLUMNS
    if row_block >= atom_blocks:
        return
    if tl.load(block_active + row_block) == 0:
        return

    lanes = tl.arange(0, GROUP_COLUMNS)
    first_column = column_group * GROUP_COLUMNS
    columns = first_column + lanes
    inside = (columns >= row_block) & (columns < atom_blocks)
    inside &= tl.load(block_active + columns, inside, 0) != 0
    row_bounds = row_block * 6
    column_bounds = columns * 6
    min_row_x = tl.load(reference_bounds + row_bounds)
    min_row_y = tl.load(reference_bounds + row_bounds + 1)
    min_row_z = tl.load(reference_bounds + row_bounds + 2)
    max_row_x = tl.load(reference_bounds + row_bounds + 3)
    max_row_y = tl.load(reference_bounds + row_bounds + 4)
    max_row_z = tl.load(reference_bounds + row_bounds + 5)
    min_column_x = tl.load(reference_bounds + column_bounds, inside, 0.0)
    min_column_y = tl.load(reference_bounds + column_bounds + 1, inside, 0.0)
    min_column_z = tl.load(reference_bounds + column_bounds + 2, inside, 0.0)
    max_column_x = tl.load(reference_bounds + column_bounds + 3, inside, 0.0)
    max_column_y = tl.load(reference_bounds + column_bounds + 4, inside, 0.0)
    max_column_z = tl.load(reference_bounds + column_bounds + 5, inside, 0.0)

    delta_x = tl.maximum(min_row_x - max_column_x, tl.maximum(min_column_x - max_row_x, 0.0))
    delta_y = tl.maximum(min_row_y - max_column_y, tl.maximum(min_column_y - max_row_y, 0.0))
    delta_z = tl.maximum(min_row_z - max_column_z, tl.maximum(min_column_z - max_row_z, 0.0))
    if DOUBLE:
        cutoff_low_bits = tl.cast(cutoff_float64_low, tl.uint32).to(tl.uint64)
        cutoff_high_bits = tl.cast(cutoff_float64_high, tl.uint32).to(tl.uint64)
        cutoff = (cutoff_low_bits | (cutoff_high_bits << 32)).to(tl.float64, bitcast=True)
    else:
        cutoff = tl.cast(cutoff_float32_bits, tl.int32).to(tl.float32, bitcast=True)
    cutoff_bound = cutoff * 1.0001 + 1e-6
    inside &= delta_x * delta_x + delta_y * delta_y + delta_z * delta_z <= cutoff_bound * cutoff_bound
    index = tl.max(tl.where(inside, lanes, -1), 0)
    if index < 0:
        return

    atom_offsets = tl.arange(0, BLOCK_ATOMS).to(tl.int64)
    row_atoms = row_block * BLOCK_ATOMS + atom_offsets
    row_active = row_atoms < num_atoms
    index_stride = tl.cast(residue_index_stride, tl.int64)
    row_residue = tl.load(residue_index + row_atoms * index_stride, row_active, 0)
    row_stride = tl.cast(reference_row_stride, tl.int64)
    row_x, row_y, row_z = _load_coordinates(
        reference,
        row_atoms * row_stride,
        reference_coordinate_stride,
        row_active,
        0.0,
        NEGATE_REFERENCE,
        work,
    )
    # Reuse the row for all surviving columns and each reference
    # contact mask across its assigned frames.
    while index >= 0:
        column_block = first_column + index
        column_atoms = column_block * BLOCK_ATOMS + atom_offsets
        column_active = column_atoms < num_atoms
        column_residue = tl.load(residue_index + column_atoms * index_stride, column_active, 0)
        active = (
            (row_atoms[:, None] < column_atoms[None, :])
            & column_active[None, :]
            & (row_residue[:, None] != column_residue[None, :])
        )
        column_x, column_y, column_z = _load_coordinates(
            reference,
            column_atoms * row_stride,
            reference_coordinate_stride,
            column_active,
            0.0,
            NEGATE_REFERENCE,
            work,
        )

        reference_distance = _pairwise_distance(row_x, row_y, row_z, column_x, column_y, column_z)
        contact_mask = active & (reference_distance < cutoff)
        tile_contacts = tl.sum(tl.reshape(contact_mask.to(tl.int32), (BLOCK_ATOMS * BLOCK_ATOMS,)), 0)
        if tile_contacts > 0:
            frames = tl.cast(num_frames, tl.int64)
            frame_program = tl.program_id(1).to(tl.int64)
            if frame_program == 0:
                tl.atomic_add(totals + frames, tile_contacts.to(tl.int64), sem="relaxed")
            stride = tl.cast(predicted_row_stride, tl.int64)
            for frame in range(frame_program, frames, tl.num_programs(1).to(tl.int64)):
                frame_base = _frame_offset(frame, frame_shape, frame_strides)
                predicted_row_x, predicted_row_y, predicted_row_z = _load_coordinates(
                    predicted,
                    frame_base + row_atoms * stride,
                    predicted_coordinate_stride,
                    row_active,
                    0.0,
                    NEGATE_PREDICTED,
                    work,
                )
                predicted_column_x, predicted_column_y, predicted_column_z = _load_coordinates(
                    predicted,
                    frame_base + column_atoms * stride,
                    predicted_coordinate_stride,
                    column_active,
                    0.0,
                    NEGATE_PREDICTED,
                    work,
                )
                predicted_distance = _pairwise_distance(
                    predicted_row_x,
                    predicted_row_y,
                    predicted_row_z,
                    predicted_column_x,
                    predicted_column_y,
                    predicted_column_z,
                )
                distance_error = tl.abs(predicted_distance - reference_distance)
                pair_preserved = tl.full((BLOCK_ATOMS, BLOCK_ATOMS), 0, tl.int32)
                for threshold_index in tl.static_range(len(THRESHOLDS)):
                    pair_preserved += (distance_error <= THRESHOLDS[threshold_index]).to(tl.int32)
                tile_preserved = tl.sum(
                    tl.reshape(tl.where(contact_mask, pair_preserved, 0), (BLOCK_ATOMS * BLOCK_ATOMS,)),
                    0,
                )
                tl.atomic_add(totals + frame, tile_preserved.to(tl.int64), sem="relaxed")
        index = tl.max(tl.where(inside & (lanes < index), lanes, -1), 0)
