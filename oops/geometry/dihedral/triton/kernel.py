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

from oops.core.triton import atomic_add_gradient, divide_rn, negate_float_bits, paged_program_id, row_offset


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
def _dot(left_x, left_y, left_z, right_x, right_y, right_z):
    return left_x * right_x + left_y * right_y + left_z * right_z


@triton.jit
def _cross(left_x, left_y, left_z, right_x, right_y, right_z):
    return (
        left_y * right_z - left_z * right_y,
        left_z * right_x - left_x * right_z,
        left_x * right_y - left_y * right_x,
    )


@triton.jit
def _dihedral_bonds(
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
        index_first = tl.load(index + edge_index, active, 0).to(tl.int64)
        index_second = tl.load(index + edges_int64 + edge_index, active, 0).to(tl.int64)
        index_third = tl.load(index + 2 * edges_int64 + edge_index, active, 0).to(tl.int64)
        index_last = tl.load(index + 3 * edges_int64 + edge_index, active, 0).to(tl.int64)
    else:
        edge_offset = edge_index * tl.cast(index_edge_stride, tl.int64)
        row_step = tl.cast(index_row_stride, tl.int64)
        index_first = tl.load(index + edge_offset, active, 0).to(tl.int64)
        index_second = tl.load(index + row_step + edge_offset, active, 0).to(tl.int64)
        index_third = tl.load(index + 2 * row_step + edge_offset, active, 0).to(tl.int64)
        index_last = tl.load(index + 3 * row_step + edge_offset, active, 0).to(tl.int64)

    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    if COORDINATES_CONTIGUOUS:
        if SINGLE_BATCH:
            first_base = index_first * 3
            second_base = index_second * 3
            third_base = index_third * 3
            last_base = index_last * 3
        else:
            batch_atom_base = batch_index * tl.cast(atoms, tl.int64)
            first_base = (batch_atom_base + index_first) * 3
            second_base = (batch_atom_base + index_second) * 3
            third_base = (batch_atom_base + index_third) * 3
            last_base = (batch_atom_base + index_last) * 3
        point_first_x, point_first_y, point_first_z = _load_xyz(coordinates, first_base, 1, active, False, work)
        point_second_x, point_second_y, point_second_z = _load_xyz(coordinates, second_base, 1, active, False, work)
        point_third_x, point_third_y, point_third_z = _load_xyz(coordinates, third_base, 1, active, False, work)
        point_last_x, point_last_y, point_last_z = _load_xyz(coordinates, last_base, 1, active, False, work)
    else:
        if SINGLE_BATCH:
            batch_base = tl.zeros_like(linear_index)
        else:
            batch_base = _batch_offset(
                batch_index, coordinates_batch_stride, COORDINATES_BATCH_SHAPE, COORDINATES_BATCH_STRIDES
            )
        atom_step = tl.cast(atom_stride, tl.int64)
        point_first_x, point_first_y, point_first_z = _load_xyz(
            coordinates, batch_base + index_first * atom_step, channel_stride, active, NEGATE_COORDINATES, work
        )
        point_second_x, point_second_y, point_second_z = _load_xyz(
            coordinates, batch_base + index_second * atom_step, channel_stride, active, NEGATE_COORDINATES, work
        )
        point_third_x, point_third_y, point_third_z = _load_xyz(
            coordinates, batch_base + index_third * atom_step, channel_stride, active, NEGATE_COORDINATES, work
        )
        point_last_x, point_last_y, point_last_z = _load_xyz(
            coordinates, batch_base + index_last * atom_step, channel_stride, active, NEGATE_COORDINATES, work
        )
    return (
        linear_index,
        batch_index,
        edge_index,
        index_first,
        index_second,
        index_third,
        index_last,
        active,
        point_first_x - point_second_x,
        point_first_y - point_second_y,
        point_first_z - point_second_z,
        point_third_x - point_second_x,
        point_third_y - point_second_y,
        point_third_z - point_second_z,
        point_last_x - point_third_x,
        point_last_y - point_third_y,
        point_last_z - point_third_z,
    )


@triton.jit
def _project_dihedral_bonds(
    first_x,
    first_y,
    first_z,
    middle_x,
    middle_y,
    middle_z,
    last_x,
    last_y,
    last_z,
    eps: tl.float64,
    WORK: tl.constexpr,
):
    eps_work = tl.cast(eps, WORK)
    middle_norm = libdevice.sqrt(_dot(middle_x, middle_y, middle_z, middle_x, middle_y, middle_z) + eps_work)
    axis_x = divide_rn(middle_x, middle_norm)
    axis_y = divide_rn(middle_y, middle_norm)
    axis_z = divide_rn(middle_z, middle_norm)
    first_dot = _dot(first_x, first_y, first_z, axis_x, axis_y, axis_z)
    last_dot = _dot(last_x, last_y, last_z, axis_x, axis_y, axis_z)
    first_plane_x = first_x - first_dot * axis_x
    first_plane_y = first_y - first_dot * axis_y
    first_plane_z = first_z - first_dot * axis_z
    last_plane_x = last_x - last_dot * axis_x
    last_plane_y = last_y - last_dot * axis_y
    last_plane_z = last_z - last_dot * axis_z
    axis_cross_first_x, axis_cross_first_y, axis_cross_first_z = _cross(
        axis_x, axis_y, axis_z, first_plane_x, first_plane_y, first_plane_z
    )
    cosine = _dot(first_plane_x, first_plane_y, first_plane_z, last_plane_x, last_plane_y, last_plane_z)
    sine = _dot(axis_cross_first_x, axis_cross_first_y, axis_cross_first_z, last_plane_x, last_plane_y, last_plane_z)
    return (
        middle_norm,
        axis_x,
        axis_y,
        axis_z,
        first_dot,
        last_dot,
        first_plane_x,
        first_plane_y,
        first_plane_z,
        last_plane_x,
        last_plane_y,
        last_plane_z,
        axis_cross_first_x,
        axis_cross_first_y,
        axis_cross_first_z,
        cosine,
        sine,
    )


@triton.jit
def _analytic_gradients(
    first_x,
    first_y,
    first_z,
    last_x,
    last_y,
    last_z,
    middle_norm,
    axis_x,
    axis_y,
    axis_z,
    first_dot,
    last_dot,
    first_plane_x,
    first_plane_y,
    first_plane_z,
    last_plane_x,
    last_plane_y,
    last_plane_z,
    axis_cross_first_x,
    axis_cross_first_y,
    axis_cross_first_z,
    cosine,
    sine,
    ZERO_DENOMINATOR_IS_ZERO: tl.constexpr,
):
    denominator = cosine * cosine + sine * sine
    if ZERO_DENOMINATOR_IS_ZERO:
        zero_denominator = denominator == 0.0
        cosine_gradient = tl.where(zero_denominator, 0.0, divide_rn(-sine, denominator))
        sine_gradient = tl.where(zero_denominator, 0.0, divide_rn(cosine, denominator))
    else:
        cosine_gradient = divide_rn(-sine, denominator)
        sine_gradient = divide_rn(cosine, denominator)

    last_cross_axis_x, last_cross_axis_y, last_cross_axis_z = _cross(
        last_plane_x, last_plane_y, last_plane_z, axis_x, axis_y, axis_z
    )
    first_plane_gradient_x = cosine_gradient * last_plane_x + sine_gradient * last_cross_axis_x
    first_plane_gradient_y = cosine_gradient * last_plane_y + sine_gradient * last_cross_axis_y
    first_plane_gradient_z = cosine_gradient * last_plane_z + sine_gradient * last_cross_axis_z

    last_plane_gradient_x = cosine_gradient * first_plane_x + sine_gradient * axis_cross_first_x
    last_plane_gradient_y = cosine_gradient * first_plane_y + sine_gradient * axis_cross_first_y
    last_plane_gradient_z = cosine_gradient * first_plane_z + sine_gradient * axis_cross_first_z

    first_cross_last_x, first_cross_last_y, first_cross_last_z = _cross(
        first_plane_x, first_plane_y, first_plane_z, last_plane_x, last_plane_y, last_plane_z
    )
    first_axis_gradient = _dot(
        first_plane_gradient_x, first_plane_gradient_y, first_plane_gradient_z, axis_x, axis_y, axis_z
    )
    last_axis_gradient = _dot(
        last_plane_gradient_x, last_plane_gradient_y, last_plane_gradient_z, axis_x, axis_y, axis_z
    )

    axis_gradient_x = (
        sine_gradient * first_cross_last_x
        - first_dot * first_plane_gradient_x
        - first_axis_gradient * first_x
        - last_dot * last_plane_gradient_x
        - last_axis_gradient * last_x
    )
    axis_gradient_y = (
        sine_gradient * first_cross_last_y
        - first_dot * first_plane_gradient_y
        - first_axis_gradient * first_y
        - last_dot * last_plane_gradient_y
        - last_axis_gradient * last_y
    )
    axis_gradient_z = (
        sine_gradient * first_cross_last_z
        - first_dot * first_plane_gradient_z
        - first_axis_gradient * first_z
        - last_dot * last_plane_gradient_z
        - last_axis_gradient * last_z
    )

    gradient_first_x = first_plane_gradient_x - first_axis_gradient * axis_x
    gradient_first_y = first_plane_gradient_y - first_axis_gradient * axis_y
    gradient_first_z = first_plane_gradient_z - first_axis_gradient * axis_z

    gradient_last_x = last_plane_gradient_x - last_axis_gradient * axis_x
    gradient_last_y = last_plane_gradient_y - last_axis_gradient * axis_y
    gradient_last_z = last_plane_gradient_z - last_axis_gradient * axis_z

    axis_gradient_dot = _dot(axis_gradient_x, axis_gradient_y, axis_gradient_z, axis_x, axis_y, axis_z)
    gradient_middle_x = divide_rn(axis_gradient_x - axis_gradient_dot * axis_x, middle_norm)
    gradient_middle_y = divide_rn(axis_gradient_y - axis_gradient_dot * axis_y, middle_norm)
    gradient_middle_z = divide_rn(axis_gradient_z - axis_gradient_dot * axis_z, middle_norm)

    gradient_second_x = -gradient_first_x - gradient_middle_x
    gradient_second_y = -gradient_first_y - gradient_middle_y
    gradient_second_z = -gradient_first_z - gradient_middle_z

    gradient_third_x = gradient_middle_x - gradient_last_x
    gradient_third_y = gradient_middle_y - gradient_last_y
    gradient_third_z = gradient_middle_z - gradient_last_z
    return (
        gradient_first_x,
        gradient_first_y,
        gradient_first_z,
        gradient_second_x,
        gradient_second_y,
        gradient_second_z,
        gradient_third_x,
        gradient_third_y,
        gradient_third_z,
        gradient_last_x,
        gradient_last_y,
        gradient_last_z,
    )


@triton.jit
def _scatter_quad(
    grad_coordinates,
    batch_index,
    index_first,
    index_second,
    index_third,
    index_last,
    active,
    atoms,
    grad_first_x,
    grad_first_y,
    grad_first_z,
    grad_second_x,
    grad_second_y,
    grad_second_z,
    grad_third_x,
    grad_third_y,
    grad_third_z,
    grad_last_x,
    grad_last_y,
    grad_last_z,
    SINGLE_BATCH: tl.constexpr,
    COALESCE: tl.constexpr,
    BLOCK_EDGES: tl.constexpr,
):
    if SINGLE_BATCH:
        flat_first = index_first
        flat_second = index_second
        flat_third = index_third
        flat_last = index_last
    else:
        batch_atom_base = batch_index * tl.cast(atoms, tl.int64)
        flat_first = batch_atom_base + index_first
        flat_second = batch_atom_base + index_second
        flat_third = batch_atom_base + index_third
        flat_last = batch_atom_base + index_last
    _atomic_gradient(
        grad_coordinates,
        flat_first,
        active,
        grad_first_x,
        grad_first_y,
        grad_first_z,
        COALESCE,
        BLOCK_EDGES,
    )
    _atomic_gradient(
        grad_coordinates,
        flat_second,
        active,
        grad_second_x,
        grad_second_y,
        grad_second_z,
        COALESCE,
        BLOCK_EDGES,
    )
    _atomic_gradient(
        grad_coordinates,
        flat_third,
        active,
        grad_third_x,
        grad_third_y,
        grad_third_z,
        COALESCE,
        BLOCK_EDGES,
    )
    _atomic_gradient(
        grad_coordinates,
        flat_last,
        active,
        grad_last_x,
        grad_last_y,
        grad_last_z,
        COALESCE,
        BLOCK_EDGES,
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
        "eps",
        "program_start",
    )
)
def _indexed_signed_dihedral_forward(
    coordinates,
    index,
    angle,
    gradient,
    total_edges,
    atoms,
    edges,
    coordinates_batch_stride,
    atom_stride,
    channel_stride,
    index_row_stride,
    index_edge_stride,
    eps: tl.float64,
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
        _,
        _,
        active,
        first_x,
        first_y,
        first_z,
        middle_x,
        middle_y,
        middle_z,
        last_x,
        last_y,
        last_z,
    ) = _dihedral_bonds(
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
    (
        middle_norm,
        axis_x,
        axis_y,
        axis_z,
        first_dot,
        last_dot,
        first_plane_x,
        first_plane_y,
        first_plane_z,
        last_plane_x,
        last_plane_y,
        last_plane_z,
        axis_cross_first_x,
        axis_cross_first_y,
        axis_cross_first_z,
        cosine,
        sine,
    ) = _project_dihedral_bonds(
        first_x,
        first_y,
        first_z,
        middle_x,
        middle_y,
        middle_z,
        last_x,
        last_y,
        last_z,
        eps,
        work,
    )
    signed_angle = libdevice.atan2(sine, cosine)
    tl.store(angle + linear_index, signed_angle, active)

    if WITH_GRADIENT:
        (
            gradient_first_x,
            gradient_first_y,
            gradient_first_z,
            gradient_second_x,
            gradient_second_y,
            gradient_second_z,
            gradient_third_x,
            gradient_third_y,
            gradient_third_z,
            gradient_last_x,
            gradient_last_y,
            gradient_last_z,
        ) = _analytic_gradients(
            first_x,
            first_y,
            first_z,
            last_x,
            last_y,
            last_z,
            middle_norm,
            axis_x,
            axis_y,
            axis_z,
            first_dot,
            last_dot,
            first_plane_x,
            first_plane_y,
            first_plane_z,
            last_plane_x,
            last_plane_y,
            last_plane_z,
            axis_cross_first_x,
            axis_cross_first_y,
            axis_cross_first_z,
            cosine,
            sine,
            False,
        )
        edges_int64 = tl.cast(edges, tl.int64)
        if SINGLE_BATCH:
            first_base = edge_index * 3
            second_base = (edges_int64 + edge_index) * 3
            third_base = (2 * edges_int64 + edge_index) * 3
            last_base = (3 * edges_int64 + edge_index) * 3
        else:
            batch_slot = batch_index * 4
            first_base = (batch_slot * edges_int64 + edge_index) * 3
            second_base = ((batch_slot + 1) * edges_int64 + edge_index) * 3
            third_base = ((batch_slot + 2) * edges_int64 + edge_index) * 3
            last_base = ((batch_slot + 3) * edges_int64 + edge_index) * 3
        tl.store(gradient + first_base, gradient_first_x, active)
        tl.store(gradient + first_base + 1, gradient_first_y, active)
        tl.store(gradient + first_base + 2, gradient_first_z, active)
        tl.store(gradient + second_base, gradient_second_x, active)
        tl.store(gradient + second_base + 1, gradient_second_y, active)
        tl.store(gradient + second_base + 2, gradient_second_z, active)
        tl.store(gradient + third_base, gradient_third_x, active)
        tl.store(gradient + third_base + 1, gradient_third_y, active)
        tl.store(gradient + third_base + 2, gradient_third_z, active)
        tl.store(gradient + last_base, gradient_last_x, active)
        tl.store(gradient + last_base + 1, gradient_last_y, active)
        tl.store(gradient + last_base + 2, gradient_last_z, active)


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
        "eps",
        "program_start",
    )
)
def _indexed_signed_dihedral_backward(
    coordinates,
    index,
    upstream,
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
    eps: tl.float64,
    COORDINATES_CONTIGUOUS: tl.constexpr,
    INDEX_CONTIGUOUS: tl.constexpr,
    UPSTREAM_CONTIGUOUS: tl.constexpr,
    SINGLE_BATCH: tl.constexpr,
    COORDINATES_BATCH_SHAPE: tl.constexpr,
    COORDINATES_BATCH_STRIDES: tl.constexpr,
    UPSTREAM_BATCH_SHAPE: tl.constexpr,
    UPSTREAM_BATCH_STRIDES: tl.constexpr,
    DOUBLE: tl.constexpr,
    NEGATE_COORDINATES: tl.constexpr,
    NEGATE_UPSTREAM: tl.constexpr,
    COALESCE: tl.constexpr,
    BLOCK_EDGES: tl.constexpr,
    program_start=None,
):
    tile = paged_program_id(program_start)
    (
        linear_index,
        batch_index,
        edge_index,
        index_first,
        index_second,
        index_third,
        index_last,
        active,
        first_x,
        first_y,
        first_z,
        middle_x,
        middle_y,
        middle_z,
        last_x,
        last_y,
        last_z,
    ) = _dihedral_bonds(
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
    (
        middle_norm,
        axis_x,
        axis_y,
        axis_z,
        first_dot,
        last_dot,
        first_plane_x,
        first_plane_y,
        first_plane_z,
        last_plane_x,
        last_plane_y,
        last_plane_z,
        axis_cross_first_x,
        axis_cross_first_y,
        axis_cross_first_z,
        cosine,
        sine,
    ) = _project_dihedral_bonds(
        first_x,
        first_y,
        first_z,
        middle_x,
        middle_y,
        middle_z,
        last_x,
        last_y,
        last_z,
        eps,
        work,
    )
    (
        gradient_first_x,
        gradient_first_y,
        gradient_first_z,
        gradient_second_x,
        gradient_second_y,
        gradient_second_z,
        gradient_third_x,
        gradient_third_y,
        gradient_third_z,
        gradient_last_x,
        gradient_last_y,
        gradient_last_z,
    ) = _analytic_gradients(
        first_x,
        first_y,
        first_z,
        last_x,
        last_y,
        last_z,
        middle_norm,
        axis_x,
        axis_y,
        axis_z,
        first_dot,
        last_dot,
        first_plane_x,
        first_plane_y,
        first_plane_z,
        last_plane_x,
        last_plane_y,
        last_plane_z,
        axis_cross_first_x,
        axis_cross_first_y,
        axis_cross_first_z,
        cosine,
        sine,
        True,
    )

    if UPSTREAM_CONTIGUOUS:
        upstream_offset = linear_index
    else:
        upstream_batch_base = _batch_offset(
            batch_index, upstream_batch_stride, UPSTREAM_BATCH_SHAPE, UPSTREAM_BATCH_STRIDES
        )
        upstream_offset = upstream_batch_base + edge_index * tl.cast(upstream_edge_stride, tl.int64)
    upstream_scalar = tl.load(upstream + upstream_offset, active, 0.0)
    if NEGATE_UPSTREAM:
        upstream_scalar = negate_float_bits(upstream_scalar)
    upstream_scalar = upstream_scalar.to(work)

    _scatter_quad(
        grad_coordinates,
        batch_index,
        index_first,
        index_second,
        index_third,
        index_last,
        active,
        atoms,
        upstream_scalar * gradient_first_x,
        upstream_scalar * gradient_first_y,
        upstream_scalar * gradient_first_z,
        upstream_scalar * gradient_second_x,
        upstream_scalar * gradient_second_y,
        upstream_scalar * gradient_second_z,
        upstream_scalar * gradient_third_x,
        upstream_scalar * gradient_third_y,
        upstream_scalar * gradient_third_z,
        upstream_scalar * gradient_last_x,
        upstream_scalar * gradient_last_y,
        upstream_scalar * gradient_last_z,
        SINGLE_BATCH,
        COALESCE,
        BLOCK_EDGES,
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
        "upstream_batch_stride",
        "upstream_edge_stride",
        "upstream_gradient_batch_stride",
        "upstream_gradient_slot_stride",
        "upstream_gradient_edge_stride",
        "upstream_gradient_channel_stride",
        "eps",
        "program_start",
    )
)
def _indexed_signed_dihedral_with_gradient_backward(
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
    eps: tl.float64,
    HAS_UPSTREAM_ANGLE: tl.constexpr,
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
        index_first,
        index_second,
        index_third,
        index_last,
        active,
        first_x,
        first_y,
        first_z,
        middle_x,
        middle_y,
        middle_z,
        last_x,
        last_y,
        last_z,
    ) = _dihedral_bonds(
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
    eps_work = tl.cast(eps, work)
    middle_norm = libdevice.sqrt(_dot(middle_x, middle_y, middle_z, middle_x, middle_y, middle_z) + eps_work)
    inv_middle_norm = divide_rn(tl.full((), 1.0, work), middle_norm)
    axis_x = middle_x * inv_middle_norm
    axis_y = middle_y * inv_middle_norm
    axis_z = middle_z * inv_middle_norm
    first_dot = _dot(first_x, first_y, first_z, axis_x, axis_y, axis_z)
    last_dot = _dot(last_x, last_y, last_z, axis_x, axis_y, axis_z)
    first_plane_x = first_x - first_dot * axis_x
    first_plane_y = first_y - first_dot * axis_y
    first_plane_z = first_z - first_dot * axis_z
    last_plane_x = last_x - last_dot * axis_x
    last_plane_y = last_y - last_dot * axis_y
    last_plane_z = last_z - last_dot * axis_z
    axis_cross_first_x, axis_cross_first_y, axis_cross_first_z = _cross(
        axis_x, axis_y, axis_z, first_plane_x, first_plane_y, first_plane_z
    )
    cosine = _dot(first_plane_x, first_plane_y, first_plane_z, last_plane_x, last_plane_y, last_plane_z)
    sine = _dot(axis_cross_first_x, axis_cross_first_y, axis_cross_first_z, last_plane_x, last_plane_y, last_plane_z)

    denominator = cosine * cosine + sine * sine
    inv_denominator = divide_rn(tl.full((), 1.0, work), denominator)
    cosine_gradient = -sine * inv_denominator
    sine_gradient = cosine * inv_denominator
    last_cross_axis_x, last_cross_axis_y, last_cross_axis_z = _cross(
        last_plane_x, last_plane_y, last_plane_z, axis_x, axis_y, axis_z
    )
    first_plane_gradient_x = cosine_gradient * last_plane_x + sine_gradient * last_cross_axis_x
    first_plane_gradient_y = cosine_gradient * last_plane_y + sine_gradient * last_cross_axis_y
    first_plane_gradient_z = cosine_gradient * last_plane_z + sine_gradient * last_cross_axis_z
    last_plane_gradient_x = cosine_gradient * first_plane_x + sine_gradient * axis_cross_first_x
    last_plane_gradient_y = cosine_gradient * first_plane_y + sine_gradient * axis_cross_first_y
    last_plane_gradient_z = cosine_gradient * first_plane_z + sine_gradient * axis_cross_first_z
    first_cross_last_x, first_cross_last_y, first_cross_last_z = _cross(
        first_plane_x, first_plane_y, first_plane_z, last_plane_x, last_plane_y, last_plane_z
    )
    first_axis_gradient = _dot(
        first_plane_gradient_x, first_plane_gradient_y, first_plane_gradient_z, axis_x, axis_y, axis_z
    )
    last_axis_gradient = _dot(
        last_plane_gradient_x, last_plane_gradient_y, last_plane_gradient_z, axis_x, axis_y, axis_z
    )
    axis_gradient_x = (
        sine_gradient * first_cross_last_x
        - first_dot * first_plane_gradient_x
        - first_axis_gradient * first_x
        - last_dot * last_plane_gradient_x
        - last_axis_gradient * last_x
    )
    axis_gradient_y = (
        sine_gradient * first_cross_last_y
        - first_dot * first_plane_gradient_y
        - first_axis_gradient * first_y
        - last_dot * last_plane_gradient_y
        - last_axis_gradient * last_y
    )
    axis_gradient_z = (
        sine_gradient * first_cross_last_z
        - first_dot * first_plane_gradient_z
        - first_axis_gradient * first_z
        - last_dot * last_plane_gradient_z
        - last_axis_gradient * last_z
    )
    axis_gradient_dot = _dot(axis_gradient_x, axis_gradient_y, axis_gradient_z, axis_x, axis_y, axis_z)
    gradient_middle_x = (axis_gradient_x - axis_gradient_dot * axis_x) * inv_middle_norm
    gradient_middle_y = (axis_gradient_y - axis_gradient_dot * axis_y) * inv_middle_norm
    gradient_middle_z = (axis_gradient_z - axis_gradient_dot * axis_z) * inv_middle_norm

    if UPSTREAM_GRADIENT_CONTIGUOUS:
        edges_int64 = tl.cast(edges, tl.int64)
        if SINGLE_BATCH:
            first_base = edge_index * 3
            second_base = (edges_int64 + edge_index) * 3
            third_base = (2 * edges_int64 + edge_index) * 3
            last_base = (3 * edges_int64 + edge_index) * 3
        else:
            batch_slot = batch_index * 4
            first_base = (batch_slot * edges_int64 + edge_index) * 3
            second_base = ((batch_slot + 1) * edges_int64 + edge_index) * 3
            third_base = ((batch_slot + 2) * edges_int64 + edge_index) * 3
            last_base = ((batch_slot + 3) * edges_int64 + edge_index) * 3
        upstream_first_x, upstream_first_y, upstream_first_z = _load_xyz(
            upstream_gradient, first_base, 1, active, False, work
        )
        upstream_second_x, upstream_second_y, upstream_second_z = _load_xyz(
            upstream_gradient, second_base, 1, active, False, work
        )
        upstream_third_x, upstream_third_y, upstream_third_z = _load_xyz(
            upstream_gradient, third_base, 1, active, False, work
        )
        upstream_last_x, upstream_last_y, upstream_last_z = _load_xyz(
            upstream_gradient, last_base, 1, active, False, work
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
            active,
            NEGATE_UPSTREAM_GRADIENT,
            work,
        )
        upstream_second_x, upstream_second_y, upstream_second_z = _load_xyz(
            upstream_gradient,
            upstream_gradient_base + slot_step + edge_step,
            upstream_gradient_channel_stride,
            active,
            NEGATE_UPSTREAM_GRADIENT,
            work,
        )
        upstream_third_x, upstream_third_y, upstream_third_z = _load_xyz(
            upstream_gradient,
            upstream_gradient_base + 2 * slot_step + edge_step,
            upstream_gradient_channel_stride,
            active,
            NEGATE_UPSTREAM_GRADIENT,
            work,
        )
        upstream_last_x, upstream_last_y, upstream_last_z = _load_xyz(
            upstream_gradient,
            upstream_gradient_base + 3 * slot_step + edge_step,
            upstream_gradient_channel_stride,
            active,
            NEGATE_UPSTREAM_GRADIENT,
            work,
        )

    grad_gradient_first_x = upstream_first_x - upstream_second_x
    grad_gradient_first_y = upstream_first_y - upstream_second_y
    grad_gradient_first_z = upstream_first_z - upstream_second_z

    grad_gradient_last_x = upstream_last_x - upstream_third_x
    grad_gradient_last_y = upstream_last_y - upstream_third_y
    grad_gradient_last_z = upstream_last_z - upstream_third_z

    grad_gradient_middle_x = upstream_third_x - upstream_second_x
    grad_gradient_middle_y = upstream_third_y - upstream_second_y
    grad_gradient_middle_z = upstream_third_z - upstream_second_z

    grad_axis_perp_x = grad_gradient_middle_x * inv_middle_norm
    grad_axis_perp_y = grad_gradient_middle_y * inv_middle_norm
    grad_axis_perp_z = grad_gradient_middle_z * inv_middle_norm
    middle_radial_dot = _dot(
        grad_gradient_middle_x,
        grad_gradient_middle_y,
        grad_gradient_middle_z,
        gradient_middle_x,
        gradient_middle_y,
        gradient_middle_z,
    )

    perp_dot_axis = _dot(grad_axis_perp_x, grad_axis_perp_y, grad_axis_perp_z, axis_x, axis_y, axis_z)
    grad_axis_gradient_x = grad_axis_perp_x - perp_dot_axis * axis_x
    grad_axis_gradient_y = grad_axis_perp_y - perp_dot_axis * axis_y
    grad_axis_gradient_z = grad_axis_perp_z - perp_dot_axis * axis_z

    grad_axis_x = (
        -axis_gradient_dot * grad_axis_perp_x
        - perp_dot_axis * axis_gradient_x
        - last_axis_gradient * grad_gradient_last_x
        - first_axis_gradient * grad_gradient_first_x
    )
    grad_axis_y = (
        -axis_gradient_dot * grad_axis_perp_y
        - perp_dot_axis * axis_gradient_y
        - last_axis_gradient * grad_gradient_last_y
        - first_axis_gradient * grad_gradient_first_y
    )
    grad_axis_z = (
        -axis_gradient_dot * grad_axis_perp_z
        - perp_dot_axis * axis_gradient_z
        - last_axis_gradient * grad_gradient_last_z
        - first_axis_gradient * grad_gradient_first_z
    )

    grad_last_axis_gradient = -_dot(
        grad_gradient_last_x, grad_gradient_last_y, grad_gradient_last_z, axis_x, axis_y, axis_z
    ) - _dot(grad_axis_gradient_x, grad_axis_gradient_y, grad_axis_gradient_z, last_x, last_y, last_z)
    grad_first_axis_gradient = -_dot(
        grad_gradient_first_x, grad_gradient_first_y, grad_gradient_first_z, axis_x, axis_y, axis_z
    ) - _dot(grad_axis_gradient_x, grad_axis_gradient_y, grad_axis_gradient_z, first_x, first_y, first_z)

    grad_last_plane_gradient_x = (
        grad_gradient_last_x - last_dot * grad_axis_gradient_x + grad_last_axis_gradient * axis_x
    )
    grad_last_plane_gradient_y = (
        grad_gradient_last_y - last_dot * grad_axis_gradient_y + grad_last_axis_gradient * axis_y
    )
    grad_last_plane_gradient_z = (
        grad_gradient_last_z - last_dot * grad_axis_gradient_z + grad_last_axis_gradient * axis_z
    )

    grad_first_plane_gradient_x = (
        grad_gradient_first_x - first_dot * grad_axis_gradient_x + grad_first_axis_gradient * axis_x
    )
    grad_first_plane_gradient_y = (
        grad_gradient_first_y - first_dot * grad_axis_gradient_y + grad_first_axis_gradient * axis_y
    )
    grad_first_plane_gradient_z = (
        grad_gradient_first_z - first_dot * grad_axis_gradient_z + grad_first_axis_gradient * axis_z
    )

    grad_axis_x += grad_last_axis_gradient * last_plane_gradient_x + grad_first_axis_gradient * first_plane_gradient_x
    grad_axis_y += grad_last_axis_gradient * last_plane_gradient_y + grad_first_axis_gradient * first_plane_gradient_y
    grad_axis_z += grad_last_axis_gradient * last_plane_gradient_z + grad_first_axis_gradient * first_plane_gradient_z

    grad_sine_gradient = _dot(
        grad_axis_gradient_x,
        grad_axis_gradient_y,
        grad_axis_gradient_z,
        first_cross_last_x,
        first_cross_last_y,
        first_cross_last_z,
    )
    grad_first_cross_last_x = sine_gradient * grad_axis_gradient_x
    grad_first_cross_last_y = sine_gradient * grad_axis_gradient_y
    grad_first_cross_last_z = sine_gradient * grad_axis_gradient_z
    grad_first_dot = -_dot(
        grad_axis_gradient_x,
        grad_axis_gradient_y,
        grad_axis_gradient_z,
        first_plane_gradient_x,
        first_plane_gradient_y,
        first_plane_gradient_z,
    )
    grad_last_dot = -_dot(
        grad_axis_gradient_x,
        grad_axis_gradient_y,
        grad_axis_gradient_z,
        last_plane_gradient_x,
        last_plane_gradient_y,
        last_plane_gradient_z,
    )
    grad_first_x = -first_axis_gradient * grad_axis_gradient_x
    grad_first_y = -first_axis_gradient * grad_axis_gradient_y
    grad_first_z = -first_axis_gradient * grad_axis_gradient_z
    grad_last_x = -last_axis_gradient * grad_axis_gradient_x
    grad_last_y = -last_axis_gradient * grad_axis_gradient_y
    grad_last_z = -last_axis_gradient * grad_axis_gradient_z

    grad_first_plane_x, grad_first_plane_y, grad_first_plane_z = _cross(
        last_plane_x,
        last_plane_y,
        last_plane_z,
        grad_first_cross_last_x,
        grad_first_cross_last_y,
        grad_first_cross_last_z,
    )
    grad_last_plane_x, grad_last_plane_y, grad_last_plane_z = _cross(
        grad_first_cross_last_x,
        grad_first_cross_last_y,
        grad_first_cross_last_z,
        first_plane_x,
        first_plane_y,
        first_plane_z,
    )

    grad_cosine_gradient = _dot(
        grad_last_plane_gradient_x,
        grad_last_plane_gradient_y,
        grad_last_plane_gradient_z,
        first_plane_x,
        first_plane_y,
        first_plane_z,
    ) + _dot(
        grad_first_plane_gradient_x,
        grad_first_plane_gradient_y,
        grad_first_plane_gradient_z,
        last_plane_x,
        last_plane_y,
        last_plane_z,
    )
    grad_sine_gradient += _dot(
        grad_last_plane_gradient_x,
        grad_last_plane_gradient_y,
        grad_last_plane_gradient_z,
        axis_cross_first_x,
        axis_cross_first_y,
        axis_cross_first_z,
    ) + _dot(
        grad_first_plane_gradient_x,
        grad_first_plane_gradient_y,
        grad_first_plane_gradient_z,
        last_cross_axis_x,
        last_cross_axis_y,
        last_cross_axis_z,
    )
    grad_first_plane_x += cosine_gradient * grad_last_plane_gradient_x
    grad_first_plane_y += cosine_gradient * grad_last_plane_gradient_y
    grad_first_plane_z += cosine_gradient * grad_last_plane_gradient_z
    grad_axis_cross_first_x = sine_gradient * grad_last_plane_gradient_x
    grad_axis_cross_first_y = sine_gradient * grad_last_plane_gradient_y
    grad_axis_cross_first_z = sine_gradient * grad_last_plane_gradient_z
    grad_last_plane_x += cosine_gradient * grad_first_plane_gradient_x
    grad_last_plane_y += cosine_gradient * grad_first_plane_gradient_y
    grad_last_plane_z += cosine_gradient * grad_first_plane_gradient_z
    grad_last_cross_axis_x = sine_gradient * grad_first_plane_gradient_x
    grad_last_cross_axis_y = sine_gradient * grad_first_plane_gradient_y
    grad_last_cross_axis_z = sine_gradient * grad_first_plane_gradient_z

    cross_last_x, cross_last_y, cross_last_z = _cross(
        axis_x, axis_y, axis_z, grad_last_cross_axis_x, grad_last_cross_axis_y, grad_last_cross_axis_z
    )
    cross_axis_x, cross_axis_y, cross_axis_z = _cross(
        grad_last_cross_axis_x,
        grad_last_cross_axis_y,
        grad_last_cross_axis_z,
        last_plane_x,
        last_plane_y,
        last_plane_z,
    )
    grad_last_plane_x += cross_last_x
    grad_last_plane_y += cross_last_y
    grad_last_plane_z += cross_last_z
    grad_axis_x += cross_axis_x
    grad_axis_y += cross_axis_y
    grad_axis_z += cross_axis_z

    grad_denominator = -(grad_sine_gradient * sine_gradient + grad_cosine_gradient * cosine_gradient) * inv_denominator
    grad_cosine = grad_sine_gradient * inv_denominator + 2.0 * cosine * grad_denominator
    grad_sine = -grad_cosine_gradient * inv_denominator + 2.0 * sine * grad_denominator

    if HAS_UPSTREAM_ANGLE:
        if UPSTREAM_CONTIGUOUS:
            upstream_offset = linear_index
        else:
            upstream_batch_base = _batch_offset(
                batch_index, upstream_batch_stride, UPSTREAM_BATCH_SHAPE, UPSTREAM_BATCH_STRIDES
            )
            upstream_offset = upstream_batch_base + edge_index * tl.cast(upstream_edge_stride, tl.int64)
        upstream_scalar = tl.load(upstream + upstream_offset, active, 0.0)
        if NEGATE_UPSTREAM:
            upstream_scalar = negate_float_bits(upstream_scalar)
        upstream_scalar = upstream_scalar.to(work)
        zero_denominator = denominator == 0.0
        grad_cosine += upstream_scalar * tl.where(zero_denominator, 0.0, cosine_gradient)
        grad_sine += upstream_scalar * tl.where(zero_denominator, 0.0, sine_gradient)

    grad_axis_cross_first_x += grad_sine * last_plane_x
    grad_axis_cross_first_y += grad_sine * last_plane_y
    grad_axis_cross_first_z += grad_sine * last_plane_z
    grad_last_plane_x += grad_sine * axis_cross_first_x + grad_cosine * first_plane_x
    grad_last_plane_y += grad_sine * axis_cross_first_y + grad_cosine * first_plane_y
    grad_last_plane_z += grad_sine * axis_cross_first_z + grad_cosine * first_plane_z
    grad_first_plane_x += grad_cosine * last_plane_x
    grad_first_plane_y += grad_cosine * last_plane_y
    grad_first_plane_z += grad_cosine * last_plane_z

    cross_first_axis_x, cross_first_axis_y, cross_first_axis_z = _cross(
        first_plane_x,
        first_plane_y,
        first_plane_z,
        grad_axis_cross_first_x,
        grad_axis_cross_first_y,
        grad_axis_cross_first_z,
    )
    cross_first_plane_x, cross_first_plane_y, cross_first_plane_z = _cross(
        grad_axis_cross_first_x,
        grad_axis_cross_first_y,
        grad_axis_cross_first_z,
        axis_x,
        axis_y,
        axis_z,
    )
    grad_axis_x += cross_first_axis_x
    grad_axis_y += cross_first_axis_y
    grad_axis_z += cross_first_axis_z
    grad_first_plane_x += cross_first_plane_x
    grad_first_plane_y += cross_first_plane_y
    grad_first_plane_z += cross_first_plane_z

    grad_last_dot -= _dot(grad_last_plane_x, grad_last_plane_y, grad_last_plane_z, axis_x, axis_y, axis_z)
    grad_first_dot -= _dot(grad_first_plane_x, grad_first_plane_y, grad_first_plane_z, axis_x, axis_y, axis_z)

    grad_last_x += grad_last_plane_x + grad_last_dot * axis_x
    grad_last_y += grad_last_plane_y + grad_last_dot * axis_y
    grad_last_z += grad_last_plane_z + grad_last_dot * axis_z

    grad_first_x += grad_first_plane_x + grad_first_dot * axis_x
    grad_first_y += grad_first_plane_y + grad_first_dot * axis_y
    grad_first_z += grad_first_plane_z + grad_first_dot * axis_z

    grad_axis_x += (
        grad_last_dot * last_x
        + grad_first_dot * first_x
        - last_dot * grad_last_plane_x
        - first_dot * grad_first_plane_x
    )
    grad_axis_y += (
        grad_last_dot * last_y
        + grad_first_dot * first_y
        - last_dot * grad_last_plane_y
        - first_dot * grad_first_plane_y
    )
    grad_axis_z += (
        grad_last_dot * last_z
        + grad_first_dot * first_z
        - last_dot * grad_last_plane_z
        - first_dot * grad_first_plane_z
    )

    radial_projection = middle_radial_dot + _dot(grad_axis_x, grad_axis_y, grad_axis_z, axis_x, axis_y, axis_z)
    grad_middle_x = (grad_axis_x - radial_projection * axis_x) * inv_middle_norm
    grad_middle_y = (grad_axis_y - radial_projection * axis_y) * inv_middle_norm
    grad_middle_z = (grad_axis_z - radial_projection * axis_z) * inv_middle_norm

    _scatter_quad(
        grad_coordinates,
        batch_index,
        index_first,
        index_second,
        index_third,
        index_last,
        active,
        atoms,
        grad_first_x,
        grad_first_y,
        grad_first_z,
        -grad_first_x - grad_middle_x,
        -grad_first_y - grad_middle_y,
        -grad_first_z - grad_middle_z,
        grad_middle_x - grad_last_x,
        grad_middle_y - grad_last_y,
        grad_middle_z - grad_last_z,
        grad_last_x,
        grad_last_y,
        grad_last_z,
        SINGLE_BATCH,
        COALESCE,
        BLOCK_EDGES,
    )
