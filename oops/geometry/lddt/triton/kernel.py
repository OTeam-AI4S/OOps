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
        "tile_start",
        "num_frames",
        "cutoff_float32_bits",
        "cutoff_float64_low",
        "cutoff_float64_high",
        "reference_row_stride",
        "reference_coordinate_stride",
        "residue_index_stride",
    )
)
def _mark_reference_contacts(
    reference,
    residue_index,
    reference_bounds,
    block_active,
    totals,
    active_tiles,
    active_masks,
    num_atoms,
    atom_blocks,
    tile_start,
    num_frames,
    cutoff_float32_bits,
    cutoff_float64_low,
    cutoff_float64_high,
    reference_row_stride,
    reference_coordinate_stride,
    residue_index_stride,
    RECORD_ACTIVE: tl.constexpr,
    DOUBLE: tl.constexpr,
    NEGATE_REFERENCE: tl.constexpr,
    BLOCK_ATOMS: tl.constexpr,
    program_start=None,
):
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    tile = tl.cast(tile_start, tl.int64) + paged_program_id(program_start)
    row_block, column_block = _tile_coordinates(tile, atom_blocks)
    row_block_active = tl.load(block_active + row_block) != 0
    column_block_active = tl.load(block_active + column_block) != 0
    if not (row_block_active & column_block_active):
        return

    row_bounds = row_block * 6
    column_bounds = column_block * 6
    min_row_x = tl.load(reference_bounds + row_bounds)
    min_row_y = tl.load(reference_bounds + row_bounds + 1)
    min_row_z = tl.load(reference_bounds + row_bounds + 2)
    max_row_x = tl.load(reference_bounds + row_bounds + 3)
    max_row_y = tl.load(reference_bounds + row_bounds + 4)
    max_row_z = tl.load(reference_bounds + row_bounds + 5)
    min_column_x = tl.load(reference_bounds + column_bounds)
    min_column_y = tl.load(reference_bounds + column_bounds + 1)
    min_column_z = tl.load(reference_bounds + column_bounds + 2)
    max_column_x = tl.load(reference_bounds + column_bounds + 3)
    max_column_y = tl.load(reference_bounds + column_bounds + 4)
    max_column_z = tl.load(reference_bounds + column_bounds + 5)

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
    if (delta_x * delta_x + delta_y * delta_y + delta_z * delta_z) > cutoff_bound * cutoff_bound:
        return

    atom_offsets = tl.arange(0, BLOCK_ATOMS).to(tl.int64)
    row_atoms = row_block * BLOCK_ATOMS + atom_offsets
    column_atoms = column_block * BLOCK_ATOMS + atom_offsets
    row_active = row_atoms < num_atoms
    column_active = column_atoms < num_atoms
    index_stride = tl.cast(residue_index_stride, tl.int64)
    row_residue = tl.load(residue_index + row_atoms * index_stride, row_active, 0)
    column_residue = tl.load(residue_index + column_atoms * index_stride, column_active, 0)
    active = (
        (row_atoms[:, None] < column_atoms[None, :])
        & column_active[None, :]
        & (row_residue[:, None] != column_residue[None, :])
    )
    if tl.max(tl.reshape(active.to(tl.int32), (BLOCK_ATOMS * BLOCK_ATOMS,)), 0) == 0:
        return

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
        tl.atomic_add(totals + frames, tile_contacts.to(tl.int64), sem="relaxed")
        if RECORD_ACTIVE:
            words_per_tile: tl.constexpr = (BLOCK_ATOMS * BLOCK_ATOMS) // 32
            slot = tl.atomic_add(totals + frames + 1, tl.full((), 1, tl.int64), sem="relaxed")
            tl.store(active_tiles + slot, (row_block << 32) | column_block)
            contact_bits = tl.reshape(contact_mask.to(tl.uint32), (words_per_tile, 32))
            bit_shifts = tl.arange(0, 32).to(tl.uint32)[None, :]
            packed_words = tl.sum(contact_bits << bit_shifts, 1).to(tl.int32)
            tl.store(active_masks + slot * words_per_tile + tl.arange(0, words_per_tile), packed_words)


@triton.jit(
    do_not_specialize=(
        "num_atoms",
        "num_frames",
        "frame_blocks",
        "predicted_row_stride",
        "predicted_coordinate_stride",
        "reference_row_stride",
        "reference_coordinate_stride",
    )
)
def _count_active_tiles(
    predicted,
    reference,
    active_tiles,
    active_masks,
    totals,
    num_atoms,
    num_frames,
    frame_blocks,
    predicted_row_stride,
    predicted_coordinate_stride,
    reference_row_stride,
    reference_coordinate_stride,
    frame_shape,
    frame_strides,
    THRESHOLDS: tl.constexpr,
    DOUBLE: tl.constexpr,
    NEGATE_PREDICTED: tl.constexpr,
    NEGATE_REFERENCE: tl.constexpr,
    BLOCK_ATOMS: tl.constexpr,
    BLOCK_FRAMES: tl.constexpr,
):
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    frames = tl.cast(num_frames, tl.int64)
    num_active_tiles = tl.load(totals + frames + 1)
    tile_program = tl.program_id(0).to(tl.int64)
    if tile_program >= num_active_tiles:
        return

    frame_program = tl.program_id(1).to(tl.int64)
    tile_programs = tl.num_programs(0).to(tl.int64)
    frame_programs = tl.num_programs(1).to(tl.int64)
    total_frame_blocks = tl.cast(frame_blocks, tl.int64)

    reference_stride = tl.cast(reference_row_stride, tl.int64)
    predicted_stride = tl.cast(predicted_row_stride, tl.int64)

    words_per_tile: tl.constexpr = (BLOCK_ATOMS * BLOCK_ATOMS) // 32
    atom_offsets = tl.arange(0, BLOCK_ATOMS).to(tl.int64)
    word_offsets = tl.arange(0, words_per_tile)
    bit_shifts = tl.arange(0, 32).to(tl.uint32)[None, :]
    frame_offsets = tl.arange(0, BLOCK_FRAMES).to(tl.int64)

    for frame_block in range(frame_program, total_frame_blocks, frame_programs):
        frame_start = frame_block * BLOCK_FRAMES
        active_frames = tl.minimum(BLOCK_FRAMES, frames - frame_start).to(tl.int32)
        preserved_totals = tl.full((BLOCK_FRAMES,), 0, tl.int64)

        for slot in range(tile_program, num_active_tiles, tile_programs):
            packed_tile = tl.load(active_tiles + slot)
            row_block = packed_tile >> 32
            column_block = packed_tile & 0xFFFFFFFF
            packed_words = tl.load(active_masks + slot * words_per_tile + word_offsets).to(tl.uint32)
            active = tl.reshape(((packed_words[:, None] >> bit_shifts) & 1) != 0, (BLOCK_ATOMS, BLOCK_ATOMS))

            row_atoms = row_block * BLOCK_ATOMS + atom_offsets
            column_atoms = column_block * BLOCK_ATOMS + atom_offsets
            row_active = row_atoms < num_atoms
            column_active = column_atoms < num_atoms

            reference_row_x, reference_row_y, reference_row_z = _load_coordinates(
                reference,
                row_atoms * reference_stride,
                reference_coordinate_stride,
                row_active,
                0.0,
                NEGATE_REFERENCE,
                work,
            )
            reference_column_x, reference_column_y, reference_column_z = _load_coordinates(
                reference,
                column_atoms * reference_stride,
                reference_coordinate_stride,
                column_active,
                0.0,
                NEGATE_REFERENCE,
                work,
            )
            reference_distance = _pairwise_distance(
                reference_row_x,
                reference_row_y,
                reference_row_z,
                reference_column_x,
                reference_column_y,
                reference_column_z,
            )

            row_predicted_base = row_atoms * predicted_stride
            column_predicted_base = column_atoms * predicted_stride
            for local_frame in range(active_frames):
                frame_base = _frame_offset(frame_start + local_frame, frame_shape, frame_strides)
                predicted_row_x, predicted_row_y, predicted_row_z = _load_coordinates(
                    predicted,
                    frame_base + row_predicted_base,
                    predicted_coordinate_stride,
                    row_active,
                    0.0,
                    NEGATE_PREDICTED,
                    work,
                )
                predicted_column_x, predicted_column_y, predicted_column_z = _load_coordinates(
                    predicted,
                    frame_base + column_predicted_base,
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
                    tl.reshape(tl.where(active, pair_preserved, 0), (BLOCK_ATOMS * BLOCK_ATOMS,)),
                    0,
                )
                preserved_totals += tl.where(frame_offsets == local_frame, tile_preserved.to(tl.int64), 0)

        tl.atomic_add(
            totals + frame_start + frame_offsets,
            preserved_totals,
            frame_offsets < active_frames,
            sem="relaxed",
        )
