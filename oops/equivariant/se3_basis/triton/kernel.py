# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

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
def _gather_basis_tile(
    harmonics,
    harmonic_indices,
    coefficients,
    slots,
    output,
    edge_count,
    task,
    degree: tl.constexpr,
    slot_start: tl.constexpr,
    rows: tl.constexpr,
    factors: tl.constexpr,
    columns: tl.constexpr,
    terms: tl.constexpr,
    BLOCK_EDGES: tl.constexpr,
    BLOCK_CELLS: tl.constexpr,
    DOUBLE: tl.constexpr,
):
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    cells: tl.constexpr = rows * factors * columns
    cell_tiles: tl.constexpr = triton.cdiv(cells, BLOCK_CELLS)
    harmonic_width: tl.constexpr = (2 * degree + 1) ** 2
    edges = task // cell_tiles * BLOCK_EDGES + tl.arange(0, BLOCK_EDGES)
    cell = task % cell_tiles * BLOCK_CELLS + tl.arange(0, BLOCK_CELLS)
    cell = cell.to(tl.int32 if cells < 2**31 else tl.int64)
    row = cell // (factors * columns)
    factor = cell // columns % factors
    column = cell % columns
    # Every frequency has one rectangular pair block. Fill padding and gaps in the same store.
    slot = slots + (slot_start + factor.to(tl.int64)) * 6
    first_row, end_row = tl.load(slot), tl.load(slot + 1)
    first_col, end_col = tl.load(slot + 2), tl.load(slot + 3)
    base, stride = tl.load(slot + 4), tl.load(slot + 5)
    active = (row >= first_row) & (row < end_row) & (column >= first_col) & (column < end_col)
    entry = (base + (row - first_row) * stride + column - first_col) * terms
    valid = (edges[:, None] < edge_count) & (cell[None, :] < cells)
    value = tl.zeros((BLOCK_EDGES, BLOCK_CELLS), dtype=work)
    for term in tl.static_range(terms):
        harmonic = tl.load(harmonic_indices + entry + term, mask=active, other=-1)
        coefficient = tl.load(coefficients + entry + term, mask=active, other=0.0).to(work)
        offset = edges[:, None] * harmonic_width + harmonic[None, :]
        angular = tl.load(harmonics + offset, mask=valid & (harmonic[None, :] >= 0), other=0.0).to(work)
        value += angular * coefficient[None, :]
    tl.store(output + edges[:, None] * cells + cell[None, :], value, mask=valid)


@triton.jit
def _pack_basis(
    harmonics,
    harmonic_indices,
    coefficients,
    slots,
    outputs,
    edge_count,
    task_count,
    placements: tl.constexpr,
    tile_offsets,
    degree: tl.constexpr,
    terms: tl.constexpr,
    DOUBLE: tl.constexpr,
) -> None:
    for task in range(tl.program_id(0).to(tl.int64), task_count, tl.num_programs(0)):
        for index in tl.static_range(len(placements)):
            first = tile_offsets[index]
            last = tile_offsets[index + 1]
            if (task >= first) & (task < last):
                placement: tl.constexpr = placements[index]
                _gather_basis_tile(
                    harmonics,
                    harmonic_indices,
                    coefficients,
                    slots,
                    outputs[index],
                    edge_count,
                    task - first,
                    degree,
                    placement[0],
                    placement[1],
                    placement[2],
                    placement[3],
                    terms,
                    placement[4],
                    placement[5],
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
        cell = tl.load(cell_indices + entry + term, mask=band, other=-1)
        coefficient = tl.load(coefficients + entry + term, mask=band, other=0.0).to(work)[None, :]
        row = cell // (pair_factors * outgoing_width)
        factor = cell // outgoing_width % pair_factors
        column = cell % outgoing_width
        addresses = _layout_coordinates(
            row.to(tl.int64), factor.to(tl.int64), column.to(tl.int64), incoming, outgoing, degree
        )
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
