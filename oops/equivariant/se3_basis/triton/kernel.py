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

from oops.core.triton import row_offset

_SE3_BASIS_NORM_EPS = 1.0e-12


@triton.jit
def _frequency_offset(fixed, other):
    lower = tl.minimum(other, fixed + 1)
    return lower * lower + (other - lower) * (2 * fixed + 1)


@triton.jit
def _whole_offset(outgoing, degree: tl.constexpr):
    pair_sum = outgoing * (outgoing - 1) // 2
    square_sum = pair_sum * (2 * outgoing - 1) // 3
    return (degree + 1) * outgoing + (2 * degree + 1) * pair_sum - square_sum


@triton.jit
def _layout_coordinates(row, factor, column, incoming: tl.constexpr, outgoing: tl.constexpr, degree: tl.constexpr):
    global_row = incoming * incoming + row
    global_column = outgoing * outgoing + column
    out_slot = _frequency_offset(outgoing, incoming) + factor
    in_slot = _frequency_offset(incoming, outgoing) + factor
    return (
        (row, factor, column),
        (global_row, out_slot, column),
        (row, in_slot, global_column),
        (global_row, _whole_offset(outgoing, degree) + out_slot, global_column),
    )


@triton.jit
def _offset(edges, coordinates, strides, edge_shape: tl.constexpr = ()):
    row, factor, column = coordinates
    row_stride, factor_stride, column_stride = strides[-3:]
    positions = row * row_stride + factor * factor_stride + column * column_stride
    rows = edges * strides[0] if len(strides) == 4 else row_offset(edges, edge_shape, strides[:-3])
    return rows[:, None] + positions[None, :]


@triton.jit
def _scatter_basis_tile(
    harmonics,
    harmonic_indices,
    coefficients,
    pair_output,
    out_output,
    in_output,
    whole_output,
    edge_count,
    task,
    degree: tl.constexpr,
    incoming: tl.constexpr,
    outgoing: tl.constexpr,
    pair_start: tl.constexpr,
    pad: tl.constexpr,
    fully_fused: tl.constexpr,
    total_factors: tl.constexpr,
    terms: tl.constexpr,
    BLOCK_EDGES: tl.constexpr,
    BLOCK_CELLS: tl.constexpr,
    DOUBLE: tl.constexpr,
):
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    incoming_width: tl.constexpr = 2 * incoming + 1
    outgoing_width: tl.constexpr = 2 * outgoing + 1
    pair_factors: tl.constexpr = 2 * min(incoming, outgoing) + 1
    cells: tl.constexpr = incoming_width * pair_factors * outgoing_width
    cell_tiles: tl.constexpr = triton.cdiv(cells, BLOCK_CELLS)
    width: tl.constexpr = (degree + 1) ** 2
    harmonic_width: tl.constexpr = (2 * degree + 1) ** 2
    paired_columns: tl.constexpr = outgoing_width + pad
    out_factors: tl.constexpr = (outgoing + 1) ** 2 + (degree - outgoing) * outgoing_width
    in_factors: tl.constexpr = (incoming + 1) ** 2 + (degree - incoming) * incoming_width
    edges = task // cell_tiles * BLOCK_EDGES + tl.arange(0, BLOCK_EDGES)
    cell = task % cell_tiles * BLOCK_CELLS + tl.arange(0, BLOCK_CELLS)
    row = cell // (pair_factors * outgoing_width)
    factor = cell // outgoing_width % pair_factors
    column = cell % outgoing_width
    valid = (edges[:, None] < edge_count) & (cell[None, :] < cells)
    entry = (pair_start + cell) * terms
    value = tl.zeros((BLOCK_EDGES, BLOCK_CELLS), dtype=work)
    for term in tl.static_range(terms):
        harmonic = tl.load(harmonic_indices + entry + term, mask=cell < cells, other=-1)
        coefficient = tl.load(coefficients + entry + term, mask=cell < cells, other=0.0).to(work)
        offset = edges[:, None] * harmonic_width + harmonic[None, :]
        angular = tl.load(harmonics + offset, mask=valid & (harmonic[None, :] >= 0), other=0.0).to(work)
        value += angular * coefficient[None, :]
    addresses = _layout_coordinates(row, factor, column, incoming, outgoing, degree)
    pair_strides = (incoming_width * pair_factors * paired_columns, pair_factors * paired_columns, paired_columns, 1)
    out_strides = (width * out_factors * paired_columns, out_factors * paired_columns, paired_columns, 1)
    in_strides = (incoming_width * in_factors * width, in_factors * width, width, 1)
    tl.store(pair_output + _offset(edges, addresses[0], pair_strides), value, mask=valid)
    tl.store(out_output + _offset(edges, addresses[1], out_strides), value, mask=valid)
    tl.store(in_output + _offset(edges, addresses[2], in_strides), value, mask=valid)
    if fully_fused:
        whole_strides = (width * total_factors * width, total_factors * width, width, 1)
        tl.store(whole_output + _offset(edges, addresses[3], whole_strides), value, mask=valid)


@triton.jit
def _pack_basis(
    harmonics,
    harmonic_indices,
    coefficients,
    outputs,
    edge_count,
    edge_tiles,
    task_count,
    placements: tl.constexpr,
    tile_offsets: tl.constexpr,
    degree: tl.constexpr,
    pad: tl.constexpr,
    fully_fused: tl.constexpr,
    total_factors: tl.constexpr,
    terms: tl.constexpr,
    BLOCK_EDGES: tl.constexpr,
    BLOCK_CELLS: tl.constexpr,
    DOUBLE: tl.constexpr,
) -> None:
    edge_tiles = tl.cast(edge_tiles, tl.int64)
    for task in range(tl.program_id(0).to(tl.int64), task_count, tl.num_programs(0)):
        for index in tl.static_range(len(placements)):
            first = tile_offsets[index] * edge_tiles
            last = tile_offsets[index + 1] * edge_tiles
            if (task >= first) & (task < last):
                placement: tl.constexpr = placements[index]
                _scatter_basis_tile(
                    harmonics,
                    harmonic_indices,
                    coefficients,
                    outputs[index][0],
                    outputs[index][1],
                    outputs[index][2],
                    outputs[index][3],
                    edge_count,
                    task - first,
                    degree,
                    placement[0],
                    placement[1],
                    placement[2],
                    pad,
                    fully_fused,
                    total_factors,
                    terms,
                    BLOCK_EDGES,
                    BLOCK_CELLS,
                    DOUBLE,
                )


@triton.jit
def _accumulate_pair(
    total,
    cell_indices,
    coefficients,
    upstream,
    strides,
    edges,
    harmonics,
    edge_count,
    edge_shape: tl.constexpr,
    degree: tl.constexpr,
    incoming: tl.constexpr,
    outgoing: tl.constexpr,
    adjoint_start: tl.constexpr,
    terms: tl.constexpr,
    presence: tl.constexpr,
    DOUBLE: tl.constexpr,
):
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    first: tl.constexpr = (incoming - outgoing) ** 2
    last: tl.constexpr = (incoming + outgoing + 1) ** 2
    outgoing_width: tl.constexpr = 2 * outgoing + 1
    pair_factors: tl.constexpr = 2 * min(incoming, outgoing) + 1
    band = (harmonics >= first) & (harmonics < last)
    entry = adjoint_start + (harmonics - first) * terms
    for term in range(terms):
        cell = tl.load(cell_indices + entry + term, mask=band, other=-1).to(tl.int64)
        coefficient = tl.load(coefficients + entry + term, mask=band, other=0.0).to(work)[None, :]
        row = cell // (pair_factors * outgoing_width)
        factor = cell // outgoing_width % pair_factors
        column = cell % outgoing_width
        addresses = _layout_coordinates(row, factor, column, incoming, outgoing, degree)
        valid = (edges[:, None] < edge_count) & (cell[None, :] >= 0)
        grad_pair = tl.zeros(valid.shape, dtype=work)
        if presence & 1:
            grad_pair = tl.load(
                upstream[0] + _offset(edges, addresses[0], strides[0], edge_shape), mask=valid, other=0.0
            ).to(work)
        if presence & 2:
            value = tl.load(
                upstream[1] + _offset(edges, addresses[1], strides[1], edge_shape), mask=valid, other=0.0
            ).to(work)
            grad_pair += value
        if presence & 4:
            value = tl.load(
                upstream[2] + _offset(edges, addresses[2], strides[2], edge_shape), mask=valid, other=0.0
            ).to(work)
            grad_pair += value
        if presence & 8:
            value = tl.load(
                upstream[3] + _offset(edges, addresses[3], strides[3], edge_shape), mask=valid, other=0.0
            ).to(work)
            grad_pair += value
        total += coefficient * grad_pair
    return total


@triton.jit
def _pack_adjoint(
    harmonic_gradient,
    cell_indices,
    coefficients,
    upstream,
    strides,
    edge_count,
    task_count,
    placements: tl.constexpr,
    edge_shape: tl.constexpr,
    degree: tl.constexpr,
    FIRST_BATCH: tl.constexpr,
    BLOCK_EDGES: tl.constexpr,
    BLOCK_HARMONICS: tl.constexpr,
    DOUBLE: tl.constexpr,
) -> None:
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    harmonic_width: tl.constexpr = (2 * degree + 1) ** 2
    harmonic_tiles: tl.constexpr = triton.cdiv(harmonic_width, BLOCK_HARMONICS)
    for task in range(tl.program_id(0).to(tl.int64), task_count, tl.num_programs(0)):
        edges = task // harmonic_tiles * BLOCK_EDGES + tl.arange(0, BLOCK_EDGES)
        harmonics = task % harmonic_tiles * BLOCK_HARMONICS + tl.arange(0, BLOCK_HARMONICS)
        address = edges[:, None] * harmonic_width + harmonics[None, :]
        valid = (edges[:, None] < edge_count) & (harmonics[None, :] < harmonic_width)
        if FIRST_BATCH:
            total = tl.zeros(valid.shape, dtype=work)
        else:
            total = tl.load(harmonic_gradient + address, mask=valid, other=0.0).to(work)
        for index in tl.static_range(len(placements)):
            total = _accumulate_pair(
                total,
                cell_indices,
                coefficients,
                upstream[index],
                strides[index],
                edges,
                harmonics,
                edge_count,
                edge_shape,
                degree,
                placements[index][0],
                placements[index][1],
                placements[index][2],
                placements[index][3],
                placements[index][4],
                DOUBLE,
            )
        tl.store(harmonic_gradient + address, total, mask=valid)
