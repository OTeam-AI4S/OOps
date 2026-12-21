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

from oops.core.triton import (
    atomic_add_gradient,
    divide_rn,
    maximum_nan,
    negate_float_bits,
    paged_program_id,
    row_offset,
)


@triton.jit
def _and(left, right):
    return left & right


@triton.jit
def _or(left, right):
    return left | right


@triton.jit
def _atomic_gradient(
    grad_coordinates,
    flat_atom,
    active,
    grad_x,
    grad_y,
    grad_z,
    COALESCE: tl.constexpr,
    BLOCK_EDGES: tl.constexpr,
):
    if COALESCE is not None:
        group: tl.constexpr = 32
        flat_atom = tl.reshape(flat_atom, (BLOCK_EDGES // group, group))
        active = tl.reshape(active, (BLOCK_EDGES // group, group))
        grad_x = tl.reshape(grad_x, (BLOCK_EDGES // group, group))
        grad_y = tl.reshape(grad_y, (BLOCK_EDGES // group, group))
        grad_z = tl.reshape(grad_z, (BLOCK_EDGES // group, group))
        if COALESCE == "repeated":
            lane = tl.arange(0, group)[None, :]
            first_lane = tl.min(tl.where(active, lane, group - 1), 1)[:, None]
            endpoint = tl.gather(flat_atom, first_lane, 1)
            matches = active & (flat_atom == endpoint)
            counts = tl.sum(matches.to(tl.int32), 1)[:, None]
            leader_lane = first_lane
            last_lane = tl.max(tl.where(active, lane, 0), 1)[:, None]
            other_endpoint = tl.gather(flat_atom, last_lane, 1)
            other_matches = active & (flat_atom == other_endpoint)
            other_counts = tl.sum(other_matches.to(tl.int32), 1)[:, None]
            take_other = other_counts > counts
            leader_lane = tl.where(take_other, last_lane, leader_lane)
            matches = tl.where(take_other, other_matches, matches)
            counts = tl.maximum(counts, other_counts)
            shared = counts > 1
            leader = (lane == leader_lane) & shared
            active = active & (~matches | ~shared | leader)
            grad_x = tl.where(leader, tl.sum(tl.where(matches, grad_x, 0.0), 1)[:, None], grad_x)
            grad_y = tl.where(leader, tl.sum(tl.where(matches, grad_y, 0.0), 1)[:, None], grad_y)
            grad_z = tl.where(leader, tl.sum(tl.where(matches, grad_z, 0.0), 1)[:, None], grad_z)
        else:
            common = tl.reduce(tl.where(active, flat_atom, -1), 1, _and)
            endpoint = tl.reduce(tl.where(active, flat_atom, 0), 1, _or)
            shared = (common == endpoint)[:, None]
            leader = (tl.arange(0, group)[None, :] == 0) & active
            masked_x = tl.where(active, grad_x, 0.0)
            masked_y = tl.where(active, grad_y, 0.0)
            masked_z = tl.where(active, grad_z, 0.0)
            flat_atom = tl.where(shared, endpoint[:, None], flat_atom)
            active = tl.where(shared, leader, active)
            grad_x = tl.where(shared, tl.sum(masked_x, 1)[:, None], grad_x)
            grad_y = tl.where(shared, tl.sum(masked_y, 1)[:, None], grad_y)
            grad_z = tl.where(shared, tl.sum(masked_z, 1)[:, None], grad_z)
    offset = flat_atom * 3
    atomic_add_gradient(grad_coordinates, offset, grad_x, active)
    atomic_add_gradient(grad_coordinates, offset + 1, grad_y, active)
    atomic_add_gradient(grad_coordinates, offset + 2, grad_z, active)


@triton.jit
def _batch_offset(batch_index, batch_stride, BATCH_SHAPE: tl.constexpr, BATCH_STRIDES: tl.constexpr):
    if len(BATCH_SHAPE) > 0:
        return row_offset(batch_index, BATCH_SHAPE, BATCH_STRIDES)
    return batch_index * tl.cast(batch_stride, tl.int64)


@triton.jit
def _load_xyz(pointer, base_offset, channel_stride, active, NEGATE: tl.constexpr, WORK: tl.constexpr):
    step = tl.cast(channel_stride, tl.int64)
    value_x = tl.load(pointer + base_offset, active, 0.0)
    value_y = tl.load(pointer + base_offset + step, active, 0.0)
    value_z = tl.load(pointer + base_offset + 2 * step, active, 0.0)
    if NEGATE:
        value_x = negate_float_bits(value_x)
        value_y = negate_float_bits(value_y)
        value_z = negate_float_bits(value_z)
    return value_x.to(WORK), value_y.to(WORK), value_z.to(WORK)


@triton.jit
def _edge_displacement(
    coordinates,
    index,
    total_edges,
    atoms,
    edges,
    coordinates_batch_stride,
    atom_stride,
    channel_stride,
    index_row_stride,
    index_edge_stride,
    tile,
    COORDINATES_CONTIGUOUS: tl.constexpr,
    INDEX_CONTIGUOUS: tl.constexpr,
    SINGLE_BATCH: tl.constexpr,
    COORDINATES_BATCH_SHAPE: tl.constexpr,
    COORDINATES_BATCH_STRIDES: tl.constexpr,
    DOUBLE: tl.constexpr,
    NEGATE_COORDINATES: tl.constexpr,
    BLOCK_EDGES: tl.constexpr,
):
    linear_index = tile * BLOCK_EDGES + tl.arange(0, BLOCK_EDGES).to(tl.int64)
    active = linear_index < tl.cast(total_edges, tl.int64)
    edges_int64 = tl.cast(edges, tl.int64)
    if SINGLE_BATCH:
        batch_index = tl.zeros_like(linear_index)
        edge_index = linear_index
    else:
        batch_index = linear_index // edges_int64
        edge_index = linear_index % edges_int64
    if INDEX_CONTIGUOUS:
        first_index = tl.load(index + edge_index, active, 0).to(tl.int64)
        second_index = tl.load(index + edges_int64 + edge_index, active, 0).to(tl.int64)
    else:
        edge_offset = edge_index * tl.cast(index_edge_stride, tl.int64)
        first_index = tl.load(index + edge_offset, active, 0).to(tl.int64)
        second_index = tl.load(index + tl.cast(index_row_stride, tl.int64) + edge_offset, active, 0).to(tl.int64)
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    if COORDINATES_CONTIGUOUS:
        if SINGLE_BATCH:
            first_base = first_index * 3
            second_base = second_index * 3
        else:
            batch_atom_base = batch_index * tl.cast(atoms, tl.int64)
            first_base = (batch_atom_base + first_index) * 3
            second_base = (batch_atom_base + second_index) * 3
        first_x, first_y, first_z = _load_xyz(coordinates, first_base, 1, active, False, work)
        second_x, second_y, second_z = _load_xyz(coordinates, second_base, 1, active, False, work)
    else:
        if SINGLE_BATCH:
            batch_base = tl.zeros_like(linear_index)
        else:
            batch_base = _batch_offset(
                batch_index, coordinates_batch_stride, COORDINATES_BATCH_SHAPE, COORDINATES_BATCH_STRIDES
            )
        atom_step = tl.cast(atom_stride, tl.int64)
        first_x, first_y, first_z = _load_xyz(
            coordinates, batch_base + first_index * atom_step, channel_stride, active, NEGATE_COORDINATES, work
        )
        second_x, second_y, second_z = _load_xyz(
            coordinates, batch_base + second_index * atom_step, channel_stride, active, NEGATE_COORDINATES, work
        )
    return (
        linear_index,
        batch_index,
        edge_index,
        first_index,
        second_index,
        active,
        first_x - second_x,
        first_y - second_y,
        first_z - second_z,
    )


@triton.jit(
    do_not_specialize=(
        "total_edges",
        "atoms",
        "edges",
        "coordinates_batch_stride",
        "atom_stride",
        "channel_stride",
        "index_row_stride",
        "index_edge_stride",
        "minimum",
        "program_start",
    )
)
def _indexed_distance_forward(
    coordinates,
    index,
    distance,
    gradient,
    total_edges,
    atoms,
    edges,
    coordinates_batch_stride,
    atom_stride,
    channel_stride,
    index_row_stride,
    index_edge_stride,
    minimum: tl.float64,
    WITH_GRADIENT: tl.constexpr,
    COORDINATES_CONTIGUOUS: tl.constexpr,
    INDEX_CONTIGUOUS: tl.constexpr,
    SINGLE_BATCH: tl.constexpr,
    COORDINATES_BATCH_SHAPE: tl.constexpr,
    COORDINATES_BATCH_STRIDES: tl.constexpr,
    DOUBLE: tl.constexpr,
    NEGATE_COORDINATES: tl.constexpr,
    BLOCK_EDGES: tl.constexpr,
    program_start=None,
):
    tile = paged_program_id(program_start)
    (
        linear_index,
        batch_index,
        edge_index,
        _,
        _,
        active,
        displacement_x,
        displacement_y,
        displacement_z,
    ) = _edge_displacement(
        coordinates,
        index,
        total_edges,
        atoms,
        edges,
        coordinates_batch_stride,
        atom_stride,
        channel_stride,
        index_row_stride,
        index_edge_stride,
        tile,
        COORDINATES_CONTIGUOUS,
        INDEX_CONTIGUOUS,
        SINGLE_BATCH,
        COORDINATES_BATCH_SHAPE,
        COORDINATES_BATCH_STRIDES,
        DOUBLE,
        NEGATE_COORDINATES,
        BLOCK_EDGES,
    )
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    minimum_bound = tl.cast(minimum, work)
    raw_distance = libdevice.sqrt(
        displacement_x * displacement_x + displacement_y * displacement_y + displacement_z * displacement_z
    )
    clamped_distance = maximum_nan(raw_distance, minimum_bound)
    tl.store(distance + linear_index, clamped_distance, active)
    if WITH_GRADIENT:
        positive_unclamped = (raw_distance > 0.0) & (raw_distance >= minimum_bound)
        denominator = tl.where(positive_unclamped, raw_distance, 1.0)
        direction_x = tl.where(positive_unclamped, divide_rn(displacement_x, denominator), 0.0)
        direction_y = tl.where(positive_unclamped, divide_rn(displacement_y, denominator), 0.0)
        direction_z = tl.where(positive_unclamped, divide_rn(displacement_z, denominator), 0.0)
        edges_int64 = tl.cast(edges, tl.int64)
        if SINGLE_BATCH:
            first_base = edge_index * 3
            second_base = (edges_int64 + edge_index) * 3
        else:
            first_base = ((batch_index * 2) * edges_int64 + edge_index) * 3
            second_base = ((batch_index * 2 + 1) * edges_int64 + edge_index) * 3
        tl.store(gradient + first_base, direction_x, active)
        tl.store(gradient + first_base + 1, direction_y, active)
        tl.store(gradient + first_base + 2, direction_z, active)
        tl.store(gradient + second_base, -direction_x, active)
        tl.store(gradient + second_base + 1, -direction_y, active)
        tl.store(gradient + second_base + 2, -direction_z, active)


@triton.jit(
    do_not_specialize=(
        "total_edges",
        "atoms",
        "edges",
        "coordinates_batch_stride",
        "atom_stride",
        "channel_stride",
        "index_row_stride",
        "index_edge_stride",
        "upstream_batch_stride",
        "upstream_edge_stride",
        "upstream_gradient_batch_stride",
        "upstream_gradient_slot_stride",
        "upstream_gradient_edge_stride",
        "upstream_gradient_channel_stride",
        "minimum",
        "program_start",
    )
)
def _indexed_distance_backward(
    coordinates,
    index,
    upstream,
    upstream_gradient,
    grad_coordinates,
    total_edges,
    atoms,
    edges,
    coordinates_batch_stride,
    atom_stride,
    channel_stride,
    index_row_stride,
    index_edge_stride,
    upstream_batch_stride,
    upstream_edge_stride,
    upstream_gradient_batch_stride,
    upstream_gradient_slot_stride,
    upstream_gradient_edge_stride,
    upstream_gradient_channel_stride,
    minimum: tl.float64,
    HAS_UPSTREAM_DISTANCE: tl.constexpr,
    HAS_UPSTREAM_GRADIENT: tl.constexpr,
    COORDINATES_CONTIGUOUS: tl.constexpr,
    INDEX_CONTIGUOUS: tl.constexpr,
    UPSTREAM_CONTIGUOUS: tl.constexpr,
    UPSTREAM_GRADIENT_CONTIGUOUS: tl.constexpr,
    SINGLE_BATCH: tl.constexpr,
    COORDINATES_BATCH_SHAPE: tl.constexpr,
    COORDINATES_BATCH_STRIDES: tl.constexpr,
    UPSTREAM_BATCH_SHAPE: tl.constexpr,
    UPSTREAM_BATCH_STRIDES: tl.constexpr,
    UPSTREAM_GRADIENT_BATCH_SHAPE: tl.constexpr,
    UPSTREAM_GRADIENT_BATCH_STRIDES: tl.constexpr,
    DOUBLE: tl.constexpr,
    NEGATE_COORDINATES: tl.constexpr,
    NEGATE_UPSTREAM: tl.constexpr,
    NEGATE_UPSTREAM_GRADIENT: tl.constexpr,
    COALESCE: tl.constexpr,
    BLOCK_EDGES: tl.constexpr,
    program_start=None,
):
    tile = paged_program_id(program_start)
    (
        linear_index,
        batch_index,
        edge_index,
        first_index,
        second_index,
        active,
        displacement_x,
        displacement_y,
        displacement_z,
    ) = _edge_displacement(
        coordinates,
        index,
        total_edges,
        atoms,
        edges,
        coordinates_batch_stride,
        atom_stride,
        channel_stride,
        index_row_stride,
        index_edge_stride,
        tile,
        COORDINATES_CONTIGUOUS,
        INDEX_CONTIGUOUS,
        SINGLE_BATCH,
        COORDINATES_BATCH_SHAPE,
        COORDINATES_BATCH_STRIDES,
        DOUBLE,
        NEGATE_COORDINATES,
        BLOCK_EDGES,
    )
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    minimum_bound = tl.cast(minimum, work)
    raw_distance = libdevice.sqrt(
        displacement_x * displacement_x + displacement_y * displacement_y + displacement_z * displacement_z
    )
    differentiable = active & (raw_distance > 0.0) & (raw_distance >= minimum_bound)
    denominator = tl.where(differentiable, raw_distance, 1.0)
    direction_x = tl.where(differentiable, divide_rn(displacement_x, denominator), 0.0)
    direction_y = tl.where(differentiable, divide_rn(displacement_y, denominator), 0.0)
    direction_z = tl.where(differentiable, divide_rn(displacement_z, denominator), 0.0)

    grad_x = tl.zeros_like(direction_x)
    grad_y = tl.zeros_like(direction_y)
    grad_z = tl.zeros_like(direction_z)

    if HAS_UPSTREAM_DISTANCE:
        if UPSTREAM_CONTIGUOUS:
            upstream_offset = linear_index
        else:
            upstream_batch_base = _batch_offset(
                batch_index, upstream_batch_stride, UPSTREAM_BATCH_SHAPE, UPSTREAM_BATCH_STRIDES
            )
            upstream_offset = upstream_batch_base + edge_index * tl.cast(upstream_edge_stride, tl.int64)
        upstream_scalar = tl.load(upstream + upstream_offset, differentiable, 0.0)
        if NEGATE_UPSTREAM:
            upstream_scalar = negate_float_bits(upstream_scalar)
        upstream_scalar = upstream_scalar.to(work)
        grad_x += upstream_scalar * direction_x
        grad_y += upstream_scalar * direction_y
        grad_z += upstream_scalar * direction_z

    if HAS_UPSTREAM_GRADIENT:
        if UPSTREAM_GRADIENT_CONTIGUOUS:
            edges_int64 = tl.cast(edges, tl.int64)
            if SINGLE_BATCH:
                first_base = edge_index * 3
                second_base = (edges_int64 + edge_index) * 3
            else:
                first_base = ((batch_index * 2) * edges_int64 + edge_index) * 3
                second_base = ((batch_index * 2 + 1) * edges_int64 + edge_index) * 3
            upstream_first_x, upstream_first_y, upstream_first_z = _load_xyz(
                upstream_gradient, first_base, 1, differentiable, False, work
            )
            upstream_second_x, upstream_second_y, upstream_second_z = _load_xyz(
                upstream_gradient, second_base, 1, differentiable, False, work
            )
        else:
            upstream_gradient_base = _batch_offset(
                batch_index,
                upstream_gradient_batch_stride,
                UPSTREAM_GRADIENT_BATCH_SHAPE,
                UPSTREAM_GRADIENT_BATCH_STRIDES,
            )
            edge_step = edge_index * tl.cast(upstream_gradient_edge_stride, tl.int64)
            slot_step = tl.cast(upstream_gradient_slot_stride, tl.int64)
            upstream_first_x, upstream_first_y, upstream_first_z = _load_xyz(
                upstream_gradient,
                upstream_gradient_base + edge_step,
                upstream_gradient_channel_stride,
                differentiable,
                NEGATE_UPSTREAM_GRADIENT,
                work,
            )
            upstream_second_x, upstream_second_y, upstream_second_z = _load_xyz(
                upstream_gradient,
                upstream_gradient_base + slot_step + edge_step,
                upstream_gradient_channel_stride,
                differentiable,
                NEGATE_UPSTREAM_GRADIENT,
                work,
            )
        diff_x = upstream_first_x - upstream_second_x
        diff_y = upstream_first_y - upstream_second_y
        diff_z = upstream_first_z - upstream_second_z
        projection = diff_x * direction_x + diff_y * direction_y + diff_z * direction_z
        grad_x += tl.where(differentiable, divide_rn(diff_x - projection * direction_x, denominator), 0.0)
        grad_y += tl.where(differentiable, divide_rn(diff_y - projection * direction_y, denominator), 0.0)
        grad_z += tl.where(differentiable, divide_rn(diff_z - projection * direction_z, denominator), 0.0)

    if SINGLE_BATCH:
        flat_first = first_index
        flat_second = second_index
    else:
        batch_atom_base = batch_index * tl.cast(atoms, tl.int64)
        flat_first = batch_atom_base + first_index
        flat_second = batch_atom_base + second_index
    _atomic_gradient(
        grad_coordinates,
        flat_first,
        differentiable,
        grad_x,
        grad_y,
        grad_z,
        COALESCE,
        BLOCK_EDGES,
    )
    _atomic_gradient(
        grad_coordinates,
        flat_second,
        differentiable,
        -grad_x,
        -grad_y,
        -grad_z,
        COALESCE,
        BLOCK_EDGES,
    )
