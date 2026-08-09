# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import triton
import triton.language as tl

from oops.core.triton import feature_tile_id, negate_float_bits, paged_program_id

from .distance import _distance_norm, _distance_terms, _distance_vjp


@triton.jit
def _coordinate_xyz(coordinates, atom, layout, negative: tl.constexpr, mask=True):
    if layout is None:
        base = coordinates + atom * 3
        channel_stride = 1
    else:
        base = coordinates + atom.to(tl.int64) * layout[1]
        channel_stride = tl.cast(layout[2], tl.int64)
    x = tl.load(base, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(base + channel_stride, mask=mask, other=0.0).to(tl.float32)
    z = tl.load(base + 2 * channel_stride, mask=mask, other=0.0).to(tl.float32)
    if negative:
        return -x, -y, -z
    return x, y, z


@triton.jit
def _coordinate_batch(coordinates, batch, atoms, layout: tl.constexpr):
    if layout is None:
        return coordinates + batch * atoms * 3
    else:
        return coordinates + batch.to(tl.int64) * layout[0]


@triton.jit
def _coordinate_delta(coordinates, left, right, layout: tl.constexpr, negative: tl.constexpr, active):
    lx, ly, lz = _coordinate_xyz(coordinates, left, layout, negative, active)
    rx, ry, rz = _coordinate_xyz(coordinates, right, layout, negative, active)
    return lx - rx, ly - ry, lz - rz


@triton.jit
def _bounded_atom(atom, atoms, wide_offsets: tl.constexpr):
    bounded = tl.minimum(tl.maximum(atom, 0), atoms - 1)
    if wide_offsets:
        bounded = bounded.to(tl.int64)
    return bounded


@triton.jit
def _smooth_lddt_score(distance_difference):
    r"""Return the score and distance-error derivative.

    s(e) = mean_t sigmoid(t - e); s'(e) = -mean_t sigma_t * (1 - sigma_t).
    """
    first = tl.sigmoid(0.5 - distance_difference)
    second = tl.sigmoid(1.0 - distance_difference)
    third = tl.sigmoid(2.0 - distance_difference)
    fourth = tl.sigmoid(4.0 - distance_difference)
    score = (first + second + third + fourth) * 0.25
    slope = -0.25 * (first * (1.0 - first) + second * (1.0 - second) + third * (1.0 - third) + fourth * (1.0 - fourth))
    return score, slope


@triton.jit
def _smooth_lddt_sign(value):
    return tl.where(value > 0.0, 1.0, tl.where(value < 0.0, -1.0, 0.0))


@triton.jit
def _load_pair_value(values, batch, pair, batch_stride, layout: tl.constexpr, mask):
    if layout is None:
        return tl.load(values + batch * batch_stride + pair, mask, 0).to(tl.float32)
    else:
        if layout[0] == 0 and layout[1] == 0:
            value = tl.where(mask, tl.load(values).to(tl.float32), 0.0)
        else:
            offset = batch.to(tl.int64) * layout[0] + pair.to(tl.int64) * layout[1]
            value = tl.load(values + offset, mask, 0).to(tl.float32)
        return negate_float_bits(value) if layout[2] else value


@triton.jit
def _smooth_lddt_pair_distances(
    coordinates_ptr,
    pair_indices_ptr,
    out_ptr,
    total_pairs,
    pairs,
    atoms,
    unbatched: tl.constexpr,
    wide_offsets: tl.constexpr,
    coordinate_layout: tl.constexpr,
    coordinate_negative: tl.constexpr,
    block_pairs: tl.constexpr,
    program_start=None,
) -> None:
    row_pid = tl.program_id(0)
    if wide_offsets:
        row_pid = row_pid.to(tl.int64)
        total_pairs = tl.cast(total_pairs, tl.int64)
        pairs = tl.cast(pairs, tl.int64)
        atoms = tl.cast(atoms, tl.int64)
    if program_start is not None:
        row_pid += tl.cast(program_start, tl.int64)
    row_offsets = row_pid * block_pairs + tl.arange(0, block_pairs)
    row_mask = row_offsets < total_pairs
    batch = tl.where(row_mask, row_offsets // pairs, 0)
    pair = tl.where(row_mask, row_offsets - batch * pairs, 0)
    first_atom_index = _bounded_atom(
        tl.load(pair_indices_ptr + pair * 2, mask=row_mask, other=0),
        atoms,
        wide_offsets,
    )
    second_atom_index = _bounded_atom(
        tl.load(pair_indices_ptr + pair * 2 + 1, mask=row_mask, other=0),
        atoms,
        wide_offsets,
    )

    coordinates = coordinates_ptr if unbatched else _coordinate_batch(coordinates_ptr, batch, atoms, coordinate_layout)
    dx, dy, dz = _coordinate_delta(
        coordinates, first_atom_index, second_atom_index, coordinate_layout, coordinate_negative, row_mask
    )
    tl.store(out_ptr + row_offsets, _distance_norm(dx, dy, dz), mask=row_mask)


@triton.jit
def _smooth_lddt_pair_distances_backward_rows(
    coordinates_ptr,
    pair_indices_ptr,
    order_ptr,
    boundaries_ptr,
    upstream_ptr,
    grad_coordinates_ptr,
    pairs,
    atoms,
    unbatched: tl.constexpr,
    wide_offsets: tl.constexpr,
    coordinate_layout: tl.constexpr,
    coordinate_negative: tl.constexpr,
    upstream_layout: tl.constexpr,
    block_pairs: tl.constexpr,
    block_rows: tl.constexpr,
    row_base,
    sample,
) -> None:
    row = row_base + tl.arange(0, block_rows)
    row_mask = row < atoms
    batch = sample
    if wide_offsets:
        row = row.to(tl.int64)
        batch = batch.to(tl.int64)
    if unbatched:
        coordinate_base = 0
    else:
        coordinate_base = batch * atoms * 3
    coordinates = coordinates_ptr if unbatched else _coordinate_batch(coordinates_ptr, batch, atoms, coordinate_layout)
    row_x, row_y, row_z = _coordinate_xyz(coordinates, row, coordinate_layout, coordinate_negative, row_mask)
    start = tl.load(boundaries_ptr + row, mask=row_mask, other=0)
    stop = tl.load(boundaries_ptr + row + 1, mask=row_mask, other=0)
    if wide_offsets:
        start = start.to(tl.int64)
        stop = stop.to(tl.int64)

    grad_x = tl.zeros((block_rows, block_pairs), dtype=tl.float32)
    grad_y = tl.zeros((block_rows, block_pairs), dtype=tl.float32)
    grad_z = tl.zeros((block_rows, block_pairs), dtype=tl.float32)
    for begin in range(0, tl.max(stop - start, axis=0), block_pairs):
        slot = start[:, None] + begin + tl.arange(0, block_pairs)[None, :]
        slot_mask = row_mask[:, None] & (slot < stop[:, None])
        entry = tl.load(order_ptr + slot, mask=slot_mask, other=0)
        if wide_offsets:
            entry = entry.to(tl.int64)
        pair = entry // 2
        partner = _bounded_atom(
            tl.load(pair_indices_ptr + (entry ^ 1), mask=slot_mask, other=0),
            atoms,
            wide_offsets,
        )
        other_x, other_y, other_z = _coordinate_xyz(
            coordinates, partner, coordinate_layout, coordinate_negative, slot_mask
        )
        dx = row_x[:, None] - other_x
        dy = row_y[:, None] - other_y
        dz = row_z[:, None] - other_z
        length = _distance_terms(dx, dy, dz)
        upstream = _load_pair_value(upstream_ptr, batch, pair, pairs, upstream_layout, slot_mask)
        gx, gy, gz = _distance_vjp(dx, dy, dz, length, upstream)
        grad_x += tl.where(slot_mask, gx, 0.0)
        grad_y += tl.where(slot_mask, gy, 0.0)
        grad_z += tl.where(slot_mask, gz, 0.0)

    tl.store(grad_coordinates_ptr + coordinate_base + row * 3, tl.sum(grad_x, axis=1), mask=row_mask)
    tl.store(grad_coordinates_ptr + coordinate_base + row * 3 + 1, tl.sum(grad_y, axis=1), mask=row_mask)
    tl.store(grad_coordinates_ptr + coordinate_base + row * 3 + 2, tl.sum(grad_z, axis=1), mask=row_mask)


@triton.jit
def _smooth_lddt_pair_distances_backward(
    coordinates_ptr,
    pair_indices_ptr,
    order_ptr,
    boundaries_ptr,
    upstream_ptr,
    grad_coordinates_ptr,
    pairs,
    atoms,
    batches,
    unbatched: tl.constexpr,
    wide_offsets: tl.constexpr,
    coordinate_layout: tl.constexpr,
    coordinate_negative: tl.constexpr,
    upstream_layout: tl.constexpr,
    block_pairs: tl.constexpr,
    block_rows: tl.constexpr,
    feature_start=None,
    program_start=None,
) -> None:
    sample = feature_tile_id()
    if feature_start is not None:
        sample += tl.cast(feature_start, tl.int64)
    if sample >= batches:
        return
    row_pid = tl.program_id(0).to(tl.int64)
    if program_start is not None:
        row_pid += tl.cast(program_start, tl.int64)
    base = row_pid * block_rows
    _smooth_lddt_pair_distances_backward_rows(
        coordinates_ptr,
        pair_indices_ptr,
        order_ptr,
        boundaries_ptr,
        upstream_ptr,
        grad_coordinates_ptr,
        pairs,
        atoms,
        unbatched,
        wide_offsets,
        coordinate_layout,
        coordinate_negative,
        upstream_layout,
        block_pairs,
        block_rows,
        base,
        sample,
    )


@triton.jit
def _packed_structure(offsets, position, structures, box_size: tl.constexpr = 0):
    low = tl.full((), 0, tl.int64)
    high = tl.cast(structures, tl.int64) - 1
    while low < high:
        middle = low + (high - low) // 2
        end = tl.load(offsets + middle + 1)
        if box_size:
            end = end // box_size + middle + 1
        before_end = position < end
        high = tl.where(before_end, middle, high)
        low = tl.where(before_end, low, middle + 1)
    return low


@triton.jit
def _packed_atom_bounds(offsets, structure):
    start = tl.load(offsets + structure)
    end = tl.load(offsets + structure + 1)
    return start, end - start


@triton.jit
def _loss_atom_operands(predicted, true, nucleotide, weights, sample, layouts, repeats: tl.constexpr, start=None):
    if start is not None:
        predicted += start * layouts[0][1]
        true += start * layouts[1][1]
        nucleotide += start * layouts[2][1]
        weights += start * layouts[3][1]
    return (
        predicted + sample * layouts[0][0],
        true + (sample // repeats[0]) * layouts[1][0],
        nucleotide + (sample // repeats[1]) * layouts[2][0],
        weights + (sample // repeats[2]) * layouts[3][0],
    )


@triton.jit
def _loss_atom_weight(weights, atom, stride, negative: tl.constexpr, mask=True):
    weight = tl.load(weights + atom.to(tl.int64) * stride, mask=mask, other=0.0).to(tl.float32)
    return -weight if negative else weight


@triton.jit
def _finite_xyz(x, y, z):
    return (tl.abs(x) < float("inf")) & (tl.abs(y) < float("inf")) & (tl.abs(z) < float("inf"))


@triton.jit
def _build_smooth_lddt_reference_aabbs(
    true_ptr,
    is_nucleotide_ptr,
    coordinates_mask_ptr,
    aabb_ptr,
    atoms,
    true_batches,
    num_aabb_tiles,
    true_layout,
    nucleotide_layout,
    mask_layout,
    true_negative: tl.constexpr,
    mask_negative: tl.constexpr,
    nucleic_acid_cutoff: tl.constexpr,
    other_cutoff: tl.constexpr,
    shared_nucleotide: tl.constexpr,
    filter_bool_mask: tl.constexpr,
    block_aabb: tl.constexpr,
    program_start=None,
    packed_offsets=None,
    structures=0,
) -> None:
    pid = paged_program_id(program_start)
    if pid >= tl.cast(true_batches, tl.int64) * num_aabb_tiles:
        return
    structure = pid // num_aabb_tiles
    tile_idx = pid - structure * num_aabb_tiles
    if packed_offsets is not None:
        owner = _packed_structure(packed_offsets, tile_idx, structures, block_aabb)
        start, length = _packed_atom_bounds(packed_offsets, owner)
        tile_idx -= start // block_aabb + owner
        atoms = start + length
        first_atom = start + tile_idx * block_aabb
    else:
        first_atom = tile_idx * block_aabb
    atom = first_atom + tl.arange(0, block_aabb).to(tl.int64)
    in_range = atom < atoms
    true_base = true_ptr + structure * true_layout[0]
    tx, ty, tz = _coordinate_xyz(true_base, atom, true_layout, true_negative, in_range)
    valid = in_range & _finite_xyz(tx, ty, tz)
    if filter_bool_mask:
        w = _loss_atom_weight(
            coordinates_mask_ptr + structure * mask_layout[0], atom, mask_layout[1], mask_negative, in_range
        )
        valid &= w != 0.0
    any_valid = tl.max(valid.to(tl.int32), axis=0) != 0
    out = aabb_ptr + pid * 8
    if any_valid:
        if shared_nucleotide:
            nuc = _loss_atom_weight(
                is_nucleotide_ptr + structure * nucleotide_layout[0], atom, nucleotide_layout[1], False, in_range
            )
            atom_cutoff = tl.where(nuc != 0.0, nucleic_acid_cutoff, other_cutoff)
            tile_cutoff = tl.max(tl.where(valid, atom_cutoff, 0.0), axis=0)
        else:
            tile_cutoff = tl.maximum(nucleic_acid_cutoff, other_cutoff)
        tl.store(out, tl.min(tl.where(valid, tx, float("inf")), axis=0))
        tl.store(out + 1, tl.min(tl.where(valid, ty, float("inf")), axis=0))
        tl.store(out + 2, tl.min(tl.where(valid, tz, float("inf")), axis=0))
        tl.store(out + 3, tl.max(tl.where(valid, tx, -float("inf")), axis=0))
        tl.store(out + 4, tl.max(tl.where(valid, ty, -float("inf")), axis=0))
        tl.store(out + 5, tl.max(tl.where(valid, tz, -float("inf")), axis=0))
        tl.store(out + 6, tile_cutoff)
        tl.store(out + 7, 1.0)
    else:
        tl.store(out + tl.arange(0, 8), 0.0)


@triton.jit
def _smooth_lddt_aabb_can_contact(aabb_ptr, structure, tile_row, tile_column, num_aabb_tiles):
    r_base = aabb_ptr + (structure * num_aabb_tiles + tile_row) * 8
    c_base = aabb_ptr + (structure * num_aabb_tiles + tile_column) * 8
    valid = (tl.load(r_base + 7) != 0.0) & (tl.load(c_base + 7) != 0.0)
    cutoff_r = tl.maximum(tl.load(r_base + 6), tl.load(c_base + 6))
    min_xr, min_yr, min_zr = tl.load(r_base), tl.load(r_base + 1), tl.load(r_base + 2)
    max_xr, max_yr, max_zr = tl.load(r_base + 3), tl.load(r_base + 4), tl.load(r_base + 5)
    min_xc, min_yc, min_zc = tl.load(c_base), tl.load(c_base + 1), tl.load(c_base + 2)
    max_xc, max_yc, max_zc = tl.load(c_base + 3), tl.load(c_base + 4), tl.load(c_base + 5)
    dx = tl.maximum(min_xr - max_xc, tl.maximum(min_xc - max_xr, 0.0))
    dy = tl.maximum(min_yr - max_yc, tl.maximum(min_yc - max_yr, 0.0))
    dz = tl.maximum(min_zr - max_zc, tl.maximum(min_zc - max_zr, 0.0))
    bound = cutoff_r * 1.0001 + 1e-4
    nearby = (dx * dx + dy * dy + dz * dz) <= bound * bound
    return valid & (cutoff_r > 0.0) & ((cutoff_r >= 1e18) | nearby)


@triton.jit
def _first_contact(bits):
    return tl.inline_asm_elementwise(
        "{ .reg .b32 reversed; brev.b32 reversed, $1; clz.b32 $0, reversed; }",
        constraints="=r,r",
        args=[bits],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _smooth_lddt_point_aabb_contacts(aabb_ptr, tile_column, num_aabb_tiles, rx, ry, rz, row_cutoff):
    # Test the next 32 boxes together. Consuming one bit per iteration
    # preserves column order without serializing the box loads.
    lanes = tl.arange(0, 32)
    columns = tile_column + lanes
    live = columns < num_aabb_tiles
    c_base = aabb_ptr + tl.where(live, columns, 0) * 8
    valid = live & (tl.load(c_base + 7) != 0.0)
    max_cutoff = tl.maximum(row_cutoff, tl.load(c_base + 6))
    min_xc, min_yc, min_zc = tl.load(c_base), tl.load(c_base + 1), tl.load(c_base + 2)
    max_xc, max_yc, max_zc = tl.load(c_base + 3), tl.load(c_base + 4), tl.load(c_base + 5)
    dx = tl.maximum(min_xc - rx, tl.maximum(rx - max_xc, 0.0))
    dy = tl.maximum(min_yc - ry, tl.maximum(ry - max_yc, 0.0))
    dz = tl.maximum(min_zc - rz, tl.maximum(rz - max_zc, 0.0))
    bound = max_cutoff * 1.0001 + 1e-4
    nearby = (dx * dx + dy * dy + dz * dz) <= bound * bound
    candidates = valid & (max_cutoff > 0.0) & ((max_cutoff >= 1e18) | nearby)
    return tl.sum(candidates.to(tl.uint32) << lanes, axis=0).to(tl.uint32)


@triton.jit
def _smooth_lddt_loss_tile_distance(coordinates, row, column, row_mask, column_mask, layout, negative: tl.constexpr):
    row_x, row_y, row_z = _coordinate_xyz(coordinates, row, layout, negative, row_mask)
    column_x, column_y, column_z = _coordinate_xyz(coordinates, column, layout, negative, column_mask)
    dx = row_x[:, None] - column_x[None, :]
    dy = row_y[:, None] - column_y[None, :]
    dz = row_z[:, None] - column_z[None, :]
    return _distance_norm(dx, dy, dz)


@triton.jit
def _smooth_lddt_reference_tile(
    true, nucleotide, weights, row, column, atoms, layouts, negative: tl.constexpr, nucleic_acid_cutoff, other_cutoff
):
    row_mask = row < atoms
    column_mask = column < atoms
    distance = _smooth_lddt_loss_tile_distance(true, row, column, row_mask, column_mask, layouts[1], negative[1])
    rw = _loss_atom_weight(weights, row, layouts[3][1], negative[2], row_mask)
    cw = _loss_atom_weight(weights, column, layouts[3][1], negative[2], column_mask)
    rn = _loss_atom_weight(nucleotide, row, layouts[2][1], False, row_mask)
    cn = _loss_atom_weight(nucleotide, column, layouts[2][1], False, column_mask)
    row_cutoff = tl.where(rn != 0.0, nucleic_acid_cutoff, other_cutoff)
    col_cutoff = tl.where(cn != 0.0, nucleic_acid_cutoff, other_cutoff)
    # Distances and scores are symmetric. A pair can contribute once or twice
    # because the two endpoint cutoffs are independent.
    forward = distance < row_cutoff[:, None]
    reverse = distance < col_cutoff[None, :]
    upper = row_mask[:, None] & column_mask[None, :] & (row[:, None] < column[None, :])
    if weights.dtype.element_ty == tl.int1:
        upper &= (rw[:, None] != 0.0) & (cw[None, :] != 0.0)
    eligible = upper & (forward | reverse)
    directions = forward.to(tl.float32) + reverse.to(tl.float32)
    pair_weight = tl.where(eligible, rw[:, None] * cw[None, :], 0.0)
    return distance, eligible, pair_weight, directions


@triton.jit
def _smooth_lddt_loss_group_tile(
    predicted,
    true,
    nucleotide,
    weights,
    row,
    column,
    atoms,
    layouts,
    negative: tl.constexpr,
    nucleic_acid_cutoff,
    other_cutoff,
):
    true_distance, eligible, weight, directions = _smooth_lddt_reference_tile(
        true, nucleotide, weights, row, column, atoms, layouts, negative, nucleic_acid_cutoff, other_cutoff
    )
    predicted_distance = _smooth_lddt_loss_tile_distance(
        predicted, row, column, row < atoms, column < atoms, layouts[0], negative[0]
    )
    score, _ = _smooth_lddt_score(tl.abs(true_distance - predicted_distance))
    return tl.where(eligible, weight * score * directions, 0.0), weight * directions


@triton.jit
def _upper_tile(band, lane, columns):
    # Rows from opposite ends of a square upper triangle contain
    # (columns - band) and (band + 1) tiles, a constant-width strip.
    bottom = lane >= columns - band
    row = tl.where(bottom, columns - 1 - band, band)
    column = tl.where(bottom, lane - 1, band + lane)
    return row, column


@triton.jit(do_not_specialize=("program_start", "feature_start", "samples"))
def _smooth_lddt_loss_accumulate_groups(
    predicted_ptr,
    true_ptr,
    is_nucleotide_ptr,
    coordinates_mask_ptr,
    groups_ptr,
    atoms,
    batches,
    tile_columns,
    tiles,
    groups,
    layouts,
    repeats: tl.constexpr,
    negative: tl.constexpr,
    nucleic_acid_cutoff: tl.constexpr,
    other_cutoff: tl.constexpr,
    block_atoms: tl.constexpr,
    program_start=None,
    feature_start=None,
    packed_offsets=None,
    samples=None,
    aabb_ptr=None,
    num_aabb_tiles=0,
    sample_block: tl.constexpr = 1,
    count_groups_ptr=None,
) -> None:
    group = tl.program_id(0)
    if program_start is not None:
        group = group.to(tl.int64) + tl.cast(program_start, tl.int64)
    batch_tile = feature_tile_id()
    if feature_start is not None:
        batch_tile += tl.cast(feature_start, tl.int64)
    base_batch = batch_tile * sample_block
    if base_batch >= batches:
        return
    packed_start = None
    if packed_offsets is not None:
        owner = base_batch // samples
        sample = base_batch % samples
        packed_start, atoms = _packed_atom_bounds(packed_offsets, owner)
        tile_columns = tl.cdiv(atoms, block_atoms)
        if tiles is not None:
            tiles = tile_columns * (tile_columns + 1) // 2
        aabb_ptr += (packed_start // block_atoms + owner) * 8
    else:
        sample = base_batch
    predicted, true, nucleotide, weights = _loss_atom_operands(
        predicted_ptr, true_ptr, is_nucleotide_ptr, coordinates_mask_ptr, sample, layouts, repeats, packed_start
    )
    structure = sample // repeats[0]
    if sample_block > 1:
        row_offsets = tl.arange(0, block_atoms)
        column_offsets = tl.arange(0, block_atoms)
        sample_lanes = tl.arange(0, sample_block)
        num_acc = tl.full((sample_block,), 0.0, tl.float32)
        den_acc = tl.full((), 0.0, tl.float32)
        if count_groups_ptr is not None:
            count_acc = tl.full((), 0, tl.int64)
        for tile in tl.range(group, tiles, groups):
            band = tile // (tile_columns + 1)
            tile_row, tile_column = _upper_tile(band, tile - band * (tile_columns + 1), tile_columns)
            can_contact = _smooth_lddt_aabb_can_contact(aabb_ptr, structure, tile_row, tile_column, num_aabb_tiles)
            if can_contact:
                row = tile_row * block_atoms + row_offsets
                column = tile_column * block_atoms + column_offsets
                row_mask = row < atoms
                column_mask = column < atoms
                true_distance, eligible, pair_weight, directions = _smooth_lddt_reference_tile(
                    true, nucleotide, weights, row, column, atoms, layouts, negative, nucleic_acid_cutoff, other_cutoff
                )
                if tl.max(tl.max(eligible.to(tl.int32), axis=1), axis=0) != 0:
                    weight = pair_weight * directions
                    den_acc += tl.sum(tl.sum(weight, axis=1), axis=0)
                    if count_groups_ptr is not None:
                        count_acc += tl.sum(tl.sum(weight.to(tl.int32), axis=1), axis=0).to(tl.int64)
                    for s in tl.static_range(sample_block):
                        pred_s = predicted + s * layouts[0][0]
                        pred_dist = _smooth_lddt_loss_tile_distance(
                            pred_s, row, column, row_mask, column_mask, layouts[0], negative[0]
                        )
                        score_s, _ = _smooth_lddt_score(tl.abs(true_distance - pred_dist))
                        weighted_score = tl.where(eligible, pair_weight * score_s * directions, 0.0)
                        tile_num_s = tl.sum(tl.sum(weighted_score, axis=1), axis=0)
                        num_acc += tl.where(sample_lanes == s, tile_num_s, 0.0)
        out_batches = base_batch + sample_lanes
        out_live = out_batches < batches
        out_offsets = 2 * (out_batches * groups + group)
        tl.store(groups_ptr + out_offsets, num_acc, mask=out_live)
        tl.store(groups_ptr + out_offsets + 1, den_acc, mask=out_live)
        if count_groups_ptr is not None:
            tl.store(count_groups_ptr + out_batches * groups + group, count_acc, mask=out_live)
        return

    batch = base_batch
    row_offsets = tl.arange(0, block_atoms)
    column_offsets = tl.arange(0, block_atoms)
    numerator = tl.full((block_atoms, block_atoms), 0, tl.float32)
    denominator = tl.full((block_atoms, block_atoms), 0, tl.float32)
    if count_groups_ptr is not None:
        count_acc = tl.full((), 0, tl.int64)
    if tiles is None:
        strip_width = tile_columns + 1
        band = group.to(tl.int64) // strip_width
        lane = group.to(tl.int64) % strip_width
        while 2 * band < tile_columns:
            tile_row, tile_column = _upper_tile(band, lane, tile_columns)
            can_contact = (2 * band + 1 < tile_columns) | (lane < tile_columns - band)
            can_contact &= _smooth_lddt_aabb_can_contact(aabb_ptr, structure, tile_row, tile_column, num_aabb_tiles)
            if can_contact:
                row = tile_row * block_atoms + row_offsets
                column = tile_column * block_atoms + column_offsets
                score, weight = _smooth_lddt_loss_group_tile(
                    predicted,
                    true,
                    nucleotide,
                    weights,
                    row,
                    column,
                    atoms,
                    layouts,
                    negative,
                    nucleic_acid_cutoff,
                    other_cutoff,
                )
                numerator += score
                denominator += weight
                if count_groups_ptr is not None:
                    count_acc += tl.sum(tl.sum(weight.to(tl.int32), axis=1), axis=0).to(tl.int64)
            next_lane = lane + groups
            band += next_lane // strip_width
            lane = next_lane % strip_width
    else:
        for tile in tl.range(group, tiles, groups):
            band = tile // (tile_columns + 1)
            tile_row, tile_column = _upper_tile(band, tile - band * (tile_columns + 1), tile_columns)
            can_contact = _smooth_lddt_aabb_can_contact(aabb_ptr, structure, tile_row, tile_column, num_aabb_tiles)
            if can_contact:
                row = tile_row * block_atoms + row_offsets
                column = tile_column * block_atoms + column_offsets
                score, weight = _smooth_lddt_loss_group_tile(
                    predicted,
                    true,
                    nucleotide,
                    weights,
                    row,
                    column,
                    atoms,
                    layouts,
                    negative,
                    nucleic_acid_cutoff,
                    other_cutoff,
                )
                numerator += score
                denominator += weight
                if count_groups_ptr is not None:
                    count_acc += tl.sum(tl.sum(weight.to(tl.int32), axis=1), axis=0).to(tl.int64)
    output = groups_ptr + 2 * (batch * groups + group)
    tl.store(output, tl.sum(tl.sum(numerator, axis=1), axis=0))
    tl.store(output + 1, tl.sum(tl.sum(denominator, axis=1), axis=0))
    if count_groups_ptr is not None:
        tl.store(count_groups_ptr + batch * groups + group, count_acc)


@triton.jit(
    do_not_specialize=(
        "program_start",
        "feature_start",
        "upstream_stride",
        "upstream_structure_stride",
        "group_samples",
    )
)
def _smooth_lddt_loss_backward(
    predicted_ptr,
    true_ptr,
    is_nucleotide_ptr,
    coordinates_mask_ptr,
    accum_ptr,
    upstream_ptr,
    grad_predicted_ptr,
    grad_true_ptr,
    grad_coordinates_mask_ptr,
    atoms,
    batch,
    structures,
    group_samples,
    upstream_stride,
    upstream_negative: tl.constexpr,
    layouts,
    repeats: tl.constexpr,
    negative: tl.constexpr,
    nucleic_acid_cutoff: tl.constexpr,
    other_cutoff: tl.constexpr,
    need_grad_predicted: tl.constexpr,
    need_grad_true: tl.constexpr,
    need_grad_coordinates_mask: tl.constexpr,
    shared_true: tl.constexpr,
    shared_mask: tl.constexpr,
    block_atoms: tl.constexpr,
    wide_atoms: tl.constexpr = False,
    program_start=None,
    feature_start=None,
    packed_offsets=None,
    upstream_structure_stride=None,
    aabb_ptr=None,
    num_aabb_tiles=0,
    sample_block: tl.constexpr = 1,
) -> None:
    packed_start = None
    if packed_offsets is not None:
        output_atom = paged_program_id(program_start)
        structure = _packed_structure(packed_offsets, output_atom, structures)
        packed_start, atoms = _packed_atom_bounds(packed_offsets, structure)
        aabb_ptr += (packed_start // block_atoms + structure) * 8
        row = output_atom - packed_start
    else:
        row = paged_program_id(program_start)
        structure = feature_tile_id()
        if feature_start is not None:
            structure += tl.cast(feature_start, tl.int64)
        if structure >= structures:
            return
        output_atom = structure * atoms + row

    if need_grad_true:
        if shared_true:
            shared_true_x = tl.full((), 0.0, tl.float32)
            shared_true_y = tl.full((), 0.0, tl.float32)
            shared_true_z = tl.full((), 0.0, tl.float32)
    if need_grad_coordinates_mask:
        if shared_mask:
            shared_mask_grad = tl.full((), 0.0, tl.float32)

    atom_limit = tl.cast(atoms, tl.int64) if wide_atoms else atoms
    sample_limit = tl.cast(group_samples, tl.int64)

    lanes = tl.arange(0, sample_block)
    for s in range(0, sample_limit, sample_block):
        sample_base = structure * sample_limit + s
        sample = sample_base + lanes
        operand_sample = s if packed_offsets is not None else sample_base
        output_row = output_atom * sample_limit + s + lanes if packed_offsets is not None else sample * atoms + row
        predicted, true, nucleotide, weights = _loss_atom_operands(
            predicted_ptr,
            true_ptr,
            is_nucleotide_ptr,
            coordinates_mask_ptr,
            operand_sample,
            layouts,
            repeats,
            packed_start,
        )

        predictions = predicted + lanes.to(tl.int64) * layouts[0][0]
        numerator = tl.load(accum_ptr + sample * 2).to(tl.float32)
        denominator = tl.load(accum_ptr + sample * 2 + 1).to(tl.float32)
        clamped = tl.maximum(denominator, 1.0)
        if upstream_stride is None:
            upstream = tl.load(upstream_ptr).to(tl.float32)
            divisor = batch
        else:
            upstream_offset = (operand_sample + lanes) * upstream_stride
            if packed_offsets is not None:
                upstream_offset += structure * upstream_structure_stride
            upstream = tl.load(upstream_ptr + upstream_offset).to(tl.float32)
            divisor = 1
        if upstream_negative:
            upstream = negate_float_bits(upstream)
        grad_numerator = -upstream / (divisor * clamped)
        if need_grad_coordinates_mask:
            inverse_count = tl.div_rn(1.0, clamped)
            mask_gain = upstream * inverse_count / divisor
            mask_mean = tl.where(denominator >= 1.0, numerator * inverse_count, 0.0)

        predicted_row_x, predicted_row_y, predicted_row_z = _coordinate_xyz(predictions, row, layouts[0], negative[0])
        true_row_x, true_row_y, true_row_z = _coordinate_xyz(true, row, layouts[1], negative[1])
        row_coordinates_mask = _loss_atom_weight(weights, row, layouts[3][1], negative[2])
        row_is_nucleotide = _loss_atom_weight(nucleotide, row, layouts[2][1], False)
        row_cutoff = tl.where(row_is_nucleotide != 0.0, nucleic_acid_cutoff, other_cutoff)

        if need_grad_predicted:
            grad_predicted_x = tl.zeros((sample_block, block_atoms), dtype=tl.float32)
            grad_predicted_y = tl.zeros((sample_block, block_atoms), dtype=tl.float32)
            grad_predicted_z = tl.zeros((sample_block, block_atoms), dtype=tl.float32)
        if need_grad_true:
            grad_true_x = tl.zeros((sample_block, block_atoms), dtype=tl.float32)
            grad_true_y = tl.zeros((sample_block, block_atoms), dtype=tl.float32)
            grad_true_z = tl.zeros((sample_block, block_atoms), dtype=tl.float32)
        if need_grad_coordinates_mask:
            grad_mask = tl.zeros((sample_block, block_atoms), dtype=tl.float32)

        row_finite = _finite_xyz(true_row_x, true_row_y, true_row_z)
        if weights.dtype.element_ty == tl.int1:
            row_finite &= row_coordinates_mask != 0.0
        sample_boxes = aabb_ptr + (operand_sample // repeats[0]) * num_aabb_tiles * 8
        local_boxes = tl.cast(num_aabb_tiles, tl.int64)
        if packed_offsets is not None:
            local_boxes = tl.cdiv(atom_limit, block_atoms)
        for first_box in range(0, tl.where(row_finite, local_boxes, 0), 32):
            contact_bits = _smooth_lddt_point_aabb_contacts(
                sample_boxes, first_box, local_boxes, true_row_x, true_row_y, true_row_z, row_cutoff
            )
            while contact_bits != 0:
                start = (first_box + _first_contact(contact_bits)) * block_atoms
                contact_bits &= contact_bits - 1
                column = tl.arange(0, block_atoms).to(tl.int64) + start
                column_mask = column < atoms
                true_column_x, true_column_y, true_column_z = _coordinate_xyz(
                    true, column, layouts[1], negative[1], column_mask
                )
                column_coordinates_mask = _loss_atom_weight(weights, column, layouts[3][1], negative[2], column_mask)
                column_is_nucleotide = _loss_atom_weight(nucleotide, column, layouts[2][1], False, column_mask)
                true_dx = true_row_x - true_column_x
                true_dy = true_row_y - true_column_y
                true_dz = true_row_z - true_column_z
                true_distance = _distance_terms(true_dx, true_dy, true_dz)

                column_cutoff = tl.where(column_is_nucleotide != 0.0, nucleic_acid_cutoff, other_cutoff)
                available = column_mask & (column != row)
                if weights.dtype.element_ty == tl.int1:
                    available &= (row_coordinates_mask != 0.0) & (column_coordinates_mask != 0.0)
                selects_forward = available & (true_distance < row_cutoff)
                selects_reverse = available & (true_distance < column_cutoff)
                eligible = selects_forward | selects_reverse
                if tl.max(eligible.to(tl.int32), axis=0) != 0:
                    predicted_column_x, predicted_column_y, predicted_column_z = _coordinate_xyz(
                        predictions[:, None], column[None, :], layouts[0], negative[0], column_mask[None, :]
                    )
                    predicted_delta_x = predicted_row_x[:, None] - predicted_column_x
                    predicted_delta_y = predicted_row_y[:, None] - predicted_column_y
                    predicted_delta_z = predicted_row_z[:, None] - predicted_column_z
                    predicted_distance = _distance_terms(predicted_delta_x, predicted_delta_y, predicted_delta_z)
                    directions = selects_forward.to(tl.float32) + selects_reverse.to(tl.float32)
                    pair_weight = row_coordinates_mask * column_coordinates_mask * directions

                    signed_error = true_distance - predicted_distance
                    score, slope = _smooth_lddt_score(tl.abs(signed_error))
                    error_sign = _smooth_lddt_sign(signed_error)
                    if need_grad_predicted:
                        grad_predicted_distance = -(grad_numerator[:, None] * pair_weight[None, :]) * slope * error_sign
                        gx, gy, gz = _distance_vjp(
                            predicted_delta_x,
                            predicted_delta_y,
                            predicted_delta_z,
                            predicted_distance,
                            grad_predicted_distance,
                        )
                        grad_predicted_x += tl.where(eligible, gx, 0.0)
                        grad_predicted_y += tl.where(eligible, gy, 0.0)
                        grad_predicted_z += tl.where(eligible, gz, 0.0)
                    if need_grad_true:
                        grad_true_distance = (grad_numerator[:, None] * pair_weight[None, :]) * slope * error_sign
                        gx, gy, gz = _distance_vjp(true_dx, true_dy, true_dz, true_distance, grad_true_distance)
                        grad_true_x += tl.where(eligible, gx, 0.0)
                        grad_true_y += tl.where(eligible, gy, 0.0)
                        grad_true_z += tl.where(eligible, gz, 0.0)
                    if need_grad_coordinates_mask:
                        contribution = (
                            mask_gain[:, None] * (mask_mean[:, None] - score) * column_coordinates_mask * directions
                        )
                        grad_mask += tl.where(eligible, contribution, 0.0)

        if need_grad_predicted:
            tl.store(grad_predicted_ptr + output_row * 3, tl.sum(grad_predicted_x, axis=1))
            tl.store(grad_predicted_ptr + output_row * 3 + 1, tl.sum(grad_predicted_y, axis=1))
            tl.store(grad_predicted_ptr + output_row * 3 + 2, tl.sum(grad_predicted_z, axis=1))
        if need_grad_true:
            tx = tl.sum(grad_true_x, axis=1)
            ty = tl.sum(grad_true_y, axis=1)
            tz = tl.sum(grad_true_z, axis=1)
            if shared_true:
                shared_true_x += tl.sum(tx, axis=0)
                shared_true_y += tl.sum(ty, axis=0)
                shared_true_z += tl.sum(tz, axis=0)
            else:
                tl.store(grad_true_ptr + output_row * 3, tx)
                tl.store(grad_true_ptr + output_row * 3 + 1, ty)
                tl.store(grad_true_ptr + output_row * 3 + 2, tz)
        if need_grad_coordinates_mask:
            gm = tl.sum(grad_mask, axis=1)
            if shared_mask:
                shared_mask_grad += tl.sum(gm, axis=0)
            else:
                tl.store(grad_coordinates_mask_ptr + output_row, gm)

    if need_grad_true:
        if shared_true:
            tl.store(grad_true_ptr + output_atom * 3, shared_true_x)
            tl.store(grad_true_ptr + output_atom * 3 + 1, shared_true_y)
            tl.store(grad_true_ptr + output_atom * 3 + 2, shared_true_z)
    if need_grad_coordinates_mask:
        if shared_mask:
            tl.store(grad_coordinates_mask_ptr + output_atom, shared_mask_grad)


@triton.jit
def _smooth_lddt_mask_accumulate(
    predicted_ptr,
    true_ptr,
    mask_ptr,
    partials_ptr,
    counts_ptr,
    atoms,
    rows,
    num_groups,
    truth_batched: tl.constexpr,
    predicted_layout: tl.constexpr,
    predicted_negative: tl.constexpr,
    true_layout: tl.constexpr,
    true_negative: tl.constexpr,
    mask_strides: tl.constexpr,
    block_pairs: tl.constexpr,
    sample_block: tl.constexpr,
) -> None:
    atoms = tl.cast(atoms, tl.int64)
    rows = tl.cast(rows, tl.int64)
    num_groups = tl.cast(num_groups, tl.int64)
    group = tl.program_id(0).to(tl.int64)
    lanes = tl.arange(0, block_pairs).to(tl.int64)
    block_columns: tl.constexpr = 32
    tl.static_assert(block_columns <= block_pairs and block_pairs <= 32 * block_columns)
    tile_lanes = tl.arange(0, block_pairs // block_columns)
    numerator_acc = tl.full((sample_block, block_columns), 0.0, tl.float32)
    count_acc = tl.full((), 0, tl.int64)
    for index in tl.range(group, rows, num_groups):
        batch = index // atoms
        row = index - batch * atoms
        sample = batch * sample_block + tl.arange(0, sample_block)
        predicted = _coordinate_batch(predicted_ptr, sample, atoms, predicted_layout)
        truth = _coordinate_batch(true_ptr, batch, atoms, true_layout) if truth_batched else true_ptr
        px, py, pz = _coordinate_xyz(predicted, row, predicted_layout, predicted_negative)
        tx, ty, tz = _coordinate_xyz(truth, row, true_layout, true_negative)
        for start in range(0, atoms, block_pairs):
            cols = start + lanes
            if mask_strides is not None:
                offset = row * mask_strides[0] + cols * mask_strides[1]
            else:
                offset = row * atoms + cols
            selected = tl.load(mask_ptr + offset, mask=cols < atoms, other=0) != 0
            flags = tl.reshape(selected, (block_pairs // block_columns, block_columns))
            counts = tl.sum(flags.to(tl.int32), axis=1)
            count_acc += tl.sum(counts, axis=0) * sample_block
            contact_bits = tl.sum((counts > 0).to(tl.uint32) << tile_lanes, axis=0).to(tl.uint32)
            column_bits = tl.sum(flags.to(tl.uint32) << tile_lanes[:, None], axis=0).to(tl.uint32)
            while contact_bits != 0:
                tile = _first_contact(contact_bits)
                column = start + tile * block_columns + tl.arange(0, block_columns)
                active = ((column_bits >> tile) & 1) != 0
                contact_bits &= contact_bits - 1
                cx, cy, cz = _coordinate_xyz(
                    predicted[:, None], column[None, :], predicted_layout, predicted_negative, active[None, :]
                )
                pred_dist = _distance_norm(px[:, None] - cx, py[:, None] - cy, pz[:, None] - cz)
                x, y, z = _coordinate_xyz(truth, column, true_layout, true_negative, active)
                true_dist = _distance_norm(tx - x, ty - y, tz - z)
                score, _ = _smooth_lddt_score(tl.abs(pred_dist - true_dist[None, :]))
                numerator_acc += tl.where(active[None, :], score, 0.0)
    tl.store(partials_ptr + group, tl.sum(numerator_acc))
    tl.store(counts_ptr + group, count_acc)


@triton.jit
def _smooth_lddt_mask_tiles(
    mask_ptr,
    summary_ptr,
    atoms,
    row_tiles,
    col_tiles,
    row_stride,
    col_stride,
    tiles_per_block: tl.constexpr,
    program_start=None,
):
    # Read consecutive 32-column tiles together. Each output byte marks
    # the groups of four rows (or columns) containing a selected pair.
    pid = paged_program_id(program_start)
    blocks = tl.cdiv(tl.cast(col_tiles, tl.int64), tiles_per_block)
    tile_row = pid // blocks
    first = (pid % blocks) * tiles_per_block
    tile_col = first + tl.arange(0, tiles_per_block)
    rows = tile_row * 32 + tl.arange(0, 32)
    cols = first * 32 + tl.arange(0, 32 * tiles_per_block)
    active = (rows[:, None] < atoms) & (cols[None, :] < atoms)
    offset = rows[:, None] * row_stride + cols[None, :] * col_stride
    selected = tl.load(mask_ptr + offset, active, 0) != 0
    groups = tl.reshape(selected.to(tl.int32), (8, 4, tiles_per_block, 8, 4))
    selected_groups = tl.max(tl.max(groups, axis=4), axis=1)
    lanes = tl.arange(0, 8)
    row_flags = tl.sum(tl.max(selected_groups, axis=2) << lanes[:, None], axis=0)
    col_flags = tl.sum(tl.max(selected_groups, axis=0) << lanes[None, :], axis=1)
    live = tile_col < col_tiles
    tl.store(summary_ptr + tile_row * col_tiles + tile_col, row_flags, live)
    other = tl.cast(row_tiles, tl.int64) * col_tiles + tile_col * row_tiles + tile_row
    tl.store(summary_ptr + other, col_flags, live)


@triton.jit
def _smooth_lddt_mask_group_bits(summary_ptr, row, first_tile, num_tiles, row_tiles, col_tiles):
    tiles = first_tile + tl.arange(0, 32)
    live = tiles < num_tiles
    fwd_idx = tl.minimum(row // 32, row_tiles - 1) * col_tiles + tl.minimum(tiles, col_tiles - 1)
    rev_idx = tl.minimum(row // 32, col_tiles - 1) * row_tiles + tl.minimum(tiles, row_tiles - 1)
    rev_ptr = summary_ptr + tl.cast(row_tiles, tl.int64) * col_tiles
    flags = tl.load(summary_ptr + fwd_idx, live, 0) | tl.load(rev_ptr + rev_idx, live, 0)
    active = (flags.to(tl.int32) & (1 << ((row // 4) % 8))) != 0
    return tl.sum(active.to(tl.uint32) << tl.arange(0, 32), axis=0).to(tl.uint32)


@triton.jit
def _smooth_lddt_mask_backward(
    predicted_ptr,
    true_ptr,
    mask_ptr,
    summary_ptr,
    row_tiles,
    col_tiles,
    accum_ptr,
    upstream_ptr,
    grad_predicted_ptr,
    grad_true_ptr,
    atoms,
    batches,
    mask_row_stride: tl.constexpr,
    mask_column_stride: tl.constexpr,
    truth_batched: tl.constexpr,
    predicted_layout: tl.constexpr,
    predicted_negative: tl.constexpr,
    true_layout: tl.constexpr,
    true_negative: tl.constexpr,
    need_grad_predicted: tl.constexpr,
    need_grad_true: tl.constexpr,
    block_atoms: tl.constexpr,
    block_rows: tl.constexpr,
    sample_block: tl.constexpr,
    feature_start=None,
    program_start=None,
) -> None:
    # A bit in each directional summary covers four rows by 32 columns.
    tl.static_assert(block_atoms == 32 and 4 % block_rows == 0)
    row = tl.program_id(0).to(tl.int64)
    if program_start is not None:
        row += tl.cast(program_start, tl.int64)
    row_start = row * block_rows
    row = row_start + tl.arange(0, block_rows)
    row_mask = row < atoms
    if truth_batched:
        sample_tile = feature_tile_id()
        if feature_start is not None:
            sample_tile += tl.cast(feature_start, tl.int64)
        if sample_tile >= batches:
            return
        sample_begin = sample_tile
        sample_end = sample_tile + 1
    else:
        sample_begin = tl.cast(0, tl.int64)
        sample_end = tl.cast(batches, tl.int64)

    denominator = tl.maximum(tl.load(accum_ptr + 1).to(tl.float32), 1.0)
    grad_numerator = -tl.load(upstream_ptr).to(tl.float32) / denominator

    if need_grad_true:
        if not truth_batched:
            shared_true_x = tl.full((block_rows,), 0.0, tl.float32)
            shared_true_y = tl.full((block_rows,), 0.0, tl.float32)
            shared_true_z = tl.full((block_rows,), 0.0, tl.float32)

    for sample in range(sample_begin, sample_end, sample_block):
        samples = sample + tl.arange(0, sample_block)
        predicted = _coordinate_batch(predicted_ptr, samples, atoms, predicted_layout)
        truth = _coordinate_batch(true_ptr, sample, atoms, true_layout) if truth_batched else true_ptr
        predicted_row_x, predicted_row_y, predicted_row_z = _coordinate_xyz(
            predicted[:, None], row[None, :], predicted_layout, predicted_negative, row_mask[None, :]
        )
        true_row_x, true_row_y, true_row_z = _coordinate_xyz(truth, row, true_layout, true_negative, row_mask)

        if need_grad_predicted:
            grad_predicted_x = tl.zeros((sample_block, block_rows, block_atoms), dtype=tl.float32)
            grad_predicted_y = tl.zeros((sample_block, block_rows, block_atoms), dtype=tl.float32)
            grad_predicted_z = tl.zeros((sample_block, block_rows, block_atoms), dtype=tl.float32)
        if need_grad_true:
            grad_true_x = tl.zeros((sample_block, block_rows, block_atoms), dtype=tl.float32)
            grad_true_y = tl.zeros((sample_block, block_rows, block_atoms), dtype=tl.float32)
            grad_true_z = tl.zeros((sample_block, block_rows, block_atoms), dtype=tl.float32)

        num_tiles = tl.cdiv(tl.cast(atoms, tl.int64), block_atoms)
        for first_tile in range(0, num_tiles, 32):
            contact_bits = _smooth_lddt_mask_group_bits(
                summary_ptr, row_start, first_tile, num_tiles, row_tiles, col_tiles
            )
            while contact_bits != 0:
                start = (first_tile + _first_contact(contact_bits)) * block_atoms
                contact_bits &= contact_bits - 1
                column = tl.arange(0, block_atoms).to(tl.int64) + start
                column_mask = column < atoms
                active = row_mask[:, None] & column_mask[None, :]
                fwd = row[:, None] * mask_row_stride + column[None, :] * mask_column_stride
                rev = column[:, None] * mask_row_stride + row[None, :] * mask_column_stride
                forward_selected = tl.load(mask_ptr + fwd, active, 0) != 0
                reverse_selected = tl.trans(tl.load(mask_ptr + rev, tl.trans(active), 0)) != 0
                selected = forward_selected | reverse_selected
                pair_weight = forward_selected.to(tl.float32) + reverse_selected.to(tl.float32)
                predicted_column_x, predicted_column_y, predicted_column_z = _coordinate_xyz(
                    predicted[:, None], column[None, :], predicted_layout, predicted_negative, column_mask[None, :]
                )
                true_column_x, true_column_y, true_column_z = _coordinate_xyz(
                    truth, column, true_layout, true_negative, column_mask
                )

                predicted_delta_x = predicted_row_x[:, :, None] - predicted_column_x[:, None, :]
                predicted_delta_y = predicted_row_y[:, :, None] - predicted_column_y[:, None, :]
                predicted_delta_z = predicted_row_z[:, :, None] - predicted_column_z[:, None, :]
                true_dx = true_row_x[:, None] - true_column_x[None, :]
                true_dy = true_row_y[:, None] - true_column_y[None, :]
                true_dz = true_row_z[:, None] - true_column_z[None, :]
                predicted_distance = _distance_terms(predicted_delta_x, predicted_delta_y, predicted_delta_z)
                true_distance = _distance_terms(true_dx, true_dy, true_dz)

                signed_error = true_distance[None, :, :] - predicted_distance
                _score, slope = _smooth_lddt_score(tl.abs(signed_error))
                error_sign = _smooth_lddt_sign(signed_error)
                if need_grad_predicted:
                    grad_predicted_distance = -(grad_numerator * pair_weight) * slope * error_sign
                    gx, gy, gz = _distance_vjp(
                        predicted_delta_x,
                        predicted_delta_y,
                        predicted_delta_z,
                        predicted_distance,
                        grad_predicted_distance,
                    )
                    grad_predicted_x += tl.where(selected, gx, 0.0)
                    grad_predicted_y += tl.where(selected, gy, 0.0)
                    grad_predicted_z += tl.where(selected, gz, 0.0)
                if need_grad_true:
                    grad_true_distance = (grad_numerator * pair_weight) * slope * error_sign
                    gx, gy, gz = _distance_vjp(true_dx, true_dy, true_dz, true_distance, grad_true_distance)
                    grad_true_x += tl.where(selected, gx, 0.0)
                    grad_true_y += tl.where(selected, gy, 0.0)
                    grad_true_z += tl.where(selected, gz, 0.0)

        grad_base = (samples[:, None] * atoms + row[None, :]) * 3
        if need_grad_predicted:
            tl.store(grad_predicted_ptr + grad_base, tl.sum(grad_predicted_x, axis=2), mask=row_mask[None, :])
            tl.store(grad_predicted_ptr + grad_base + 1, tl.sum(grad_predicted_y, axis=2), mask=row_mask[None, :])
            tl.store(grad_predicted_ptr + grad_base + 2, tl.sum(grad_predicted_z, axis=2), mask=row_mask[None, :])
        if need_grad_true:
            tx = tl.sum(grad_true_x, axis=2)
            ty = tl.sum(grad_true_y, axis=2)
            tz = tl.sum(grad_true_z, axis=2)
            if truth_batched:
                tl.store(grad_true_ptr + grad_base, tx, mask=row_mask[None, :])
                tl.store(grad_true_ptr + grad_base + 1, ty, mask=row_mask[None, :])
                tl.store(grad_true_ptr + grad_base + 2, tz, mask=row_mask[None, :])
            else:
                shared_true_x += tl.sum(tx, axis=0)
                shared_true_y += tl.sum(ty, axis=0)
                shared_true_z += tl.sum(tz, axis=0)

    if need_grad_true:
        if not truth_batched:
            tl.store(grad_true_ptr + row * 3, shared_true_x, mask=row_mask)
            tl.store(grad_true_ptr + row * 3 + 1, shared_true_y, mask=row_mask)
            tl.store(grad_true_ptr + row * 3 + 2, shared_true_z, mask=row_mask)


@triton.jit
def _smooth_lddt_sparse_score_tile(
    predicted_ptr,
    pair_indices_ptr,
    true_distance_ptr,
    row_pid,
    total_pairs,
    pairs,
    atoms,
    true_batch_stride,
    truth_layout: tl.constexpr,
    wide_offsets: tl.constexpr,
    coordinate_layout: tl.constexpr,
    coordinate_negative: tl.constexpr,
    block_pairs: tl.constexpr,
):
    if wide_offsets:
        row_pid = row_pid.to(tl.int64)
    row_offsets = row_pid * block_pairs + tl.arange(0, block_pairs)
    row_mask = row_offsets < total_pairs
    batch = row_offsets // pairs
    pair = row_offsets - batch * pairs
    first_atom_index = _bounded_atom(
        tl.load(pair_indices_ptr + pair * 2, mask=row_mask, other=0),
        atoms,
        wide_offsets,
    )
    second_atom_index = _bounded_atom(
        tl.load(pair_indices_ptr + pair * 2 + 1, mask=row_mask, other=0),
        atoms,
        wide_offsets,
    )

    coordinates = _coordinate_batch(predicted_ptr, batch, atoms, coordinate_layout)
    dx, dy, dz = _coordinate_delta(
        coordinates, first_atom_index, second_atom_index, coordinate_layout, coordinate_negative, row_mask
    )
    predicted_distance = _distance_norm(dx, dy, dz)
    true_distance = _load_pair_value(true_distance_ptr, batch, pair, true_batch_stride, truth_layout, row_mask)
    distance_difference = tl.abs(predicted_distance - true_distance)
    score, _ = _smooth_lddt_score(distance_difference)
    return tl.where(row_mask, score, 0.0)


@triton.jit
def _smooth_lddt_sparse_accumulate(
    predicted_ptr,
    pair_indices_ptr,
    true_distance_ptr,
    partials_ptr,
    total_pairs,
    pairs,
    atoms,
    num_tiles,
    num_groups,
    true_batch_stride,
    truth_layout: tl.constexpr,
    wide_offsets: tl.constexpr,
    coordinate_layout: tl.constexpr,
    coordinate_negative: tl.constexpr,
    block_pairs: tl.constexpr,
) -> None:
    group = tl.program_id(0)
    if wide_offsets:
        total_pairs = tl.cast(total_pairs, tl.int64)
        pairs = tl.cast(pairs, tl.int64)
        atoms = tl.cast(atoms, tl.int64)
        num_tiles = tl.cast(num_tiles, tl.int64)
        num_groups = tl.cast(num_groups, tl.int64)
        group = group.to(tl.int64)
    score_acc = tl.full((block_pairs,), 0.0, tl.float32)
    for row_pid in tl.range(group, num_tiles, num_groups):
        tile_scores = _smooth_lddt_sparse_score_tile(
            predicted_ptr,
            pair_indices_ptr,
            true_distance_ptr,
            row_pid,
            total_pairs,
            pairs,
            atoms,
            true_batch_stride,
            truth_layout,
            wide_offsets,
            coordinate_layout,
            coordinate_negative,
            block_pairs,
        )
        score_acc += tile_scores
    tl.store(partials_ptr + group, tl.sum(score_acc, axis=0))


@triton.jit
def _smooth_lddt_sparse_truth_backward(
    predicted_ptr,
    pair_indices_ptr,
    true_distance_ptr,
    upstream_ptr,
    grad_true_distance_ptr,
    total_pairs,
    pairs,
    atoms,
    batches,
    true_batch_stride,
    truth_layout: tl.constexpr,
    truth_batched: tl.constexpr,
    wide_offsets: tl.constexpr,
    coordinate_layout: tl.constexpr,
    coordinate_negative: tl.constexpr,
    block_pairs: tl.constexpr,
    program_start=None,
) -> None:
    pair_pid = tl.program_id(0)
    if wide_offsets:
        pair_pid = pair_pid.to(tl.int64)
    if program_start is not None:
        pair_pid += tl.cast(program_start, tl.int64)
    lanes = tl.arange(0, block_pairs)
    if wide_offsets:
        lanes = lanes.to(tl.int64)
    row_offsets = pair_pid * block_pairs + lanes
    upstream_scale = -tl.load(upstream_ptr).to(tl.float32) / total_pairs

    if truth_batched:
        row_mask = row_offsets < total_pairs
        batch = row_offsets // pairs
        pair = row_offsets - batch * pairs
        first_atom_index = _bounded_atom(
            tl.load(pair_indices_ptr + pair * 2, mask=row_mask, other=0),
            atoms,
            wide_offsets,
        )
        second_atom_index = _bounded_atom(
            tl.load(pair_indices_ptr + pair * 2 + 1, mask=row_mask, other=0),
            atoms,
            wide_offsets,
        )
        coordinates = _coordinate_batch(predicted_ptr, batch, atoms, coordinate_layout)
        dx, dy, dz = _coordinate_delta(
            coordinates, first_atom_index, second_atom_index, coordinate_layout, coordinate_negative, row_mask
        )
        predicted_distance = _distance_norm(dx, dy, dz)
        true_distance = _load_pair_value(true_distance_ptr, batch, pair, true_batch_stride, truth_layout, row_mask)
        signed_error = predicted_distance - true_distance
        _score, slope = _smooth_lddt_score(tl.abs(signed_error))
        grad_true_distance = -(upstream_scale * slope * _smooth_lddt_sign(signed_error))
        tl.store(grad_true_distance_ptr + row_offsets, grad_true_distance, mask=row_mask)
    else:
        pair = row_offsets
        row_mask = pair < pairs
        first_atom_index = _bounded_atom(
            tl.load(pair_indices_ptr + pair * 2, mask=row_mask, other=0),
            atoms,
            wide_offsets,
        )
        second_atom_index = _bounded_atom(
            tl.load(pair_indices_ptr + pair * 2 + 1, mask=row_mask, other=0),
            atoms,
            wide_offsets,
        )
        true_distance = _load_pair_value(true_distance_ptr, 0, pair, 0, truth_layout, row_mask)
        grad_accum = tl.full((block_pairs,), 0.0, tl.float32)
        for batch in range(0, tl.cast(batches, tl.int64)):
            coordinates = _coordinate_batch(predicted_ptr, batch, atoms, coordinate_layout)
            dx, dy, dz = _coordinate_delta(
                coordinates, first_atom_index, second_atom_index, coordinate_layout, coordinate_negative, row_mask
            )
            predicted_distance = _distance_norm(dx, dy, dz)
            signed_error = predicted_distance - true_distance
            _score, slope = _smooth_lddt_score(tl.abs(signed_error))
            grad_term = -(upstream_scale * slope * _smooth_lddt_sign(signed_error))
            grad_accum += tl.where(row_mask, grad_term, 0.0)
        tl.store(grad_true_distance_ptr + pair, grad_accum, mask=row_mask)


@triton.jit
def _smooth_lddt_sparse_backward_rows(
    predicted_ptr,
    pair_indices_ptr,
    order_ptr,
    boundaries_ptr,
    true_distance_ptr,
    upstream_ptr,
    grad_predicted_ptr,
    total_pairs,
    atoms,
    true_batch_stride,
    truth_layout: tl.constexpr,
    wide_offsets: tl.constexpr,
    coordinate_layout: tl.constexpr,
    coordinate_negative: tl.constexpr,
    block_pairs: tl.constexpr,
    block_rows: tl.constexpr,
    block_samples: tl.constexpr,
    row_base,
    sample_base,
    batches,
) -> None:
    row = row_base + tl.arange(0, block_rows)
    row_mask = row < atoms
    batch = sample_base + tl.arange(0, block_samples)
    live = (batch[:, None] < batches) & row_mask[None, :]
    coordinate_base = batch[:, None] * atoms * 3 + row[None, :] * 3
    coordinates = _coordinate_batch(predicted_ptr, batch, atoms, coordinate_layout)
    row_x, row_y, row_z = _coordinate_xyz(
        coordinates[:, None], row[None, :], coordinate_layout, coordinate_negative, live
    )
    start = tl.load(boundaries_ptr + row, mask=row_mask, other=0)
    stop = tl.load(boundaries_ptr + row + 1, mask=row_mask, other=0)
    if wide_offsets:
        start = start.to(tl.int64)
        stop = stop.to(tl.int64)
    upstream = -tl.load(upstream_ptr).to(tl.float32) / total_pairs

    grad_x = tl.zeros((block_samples, block_rows, block_pairs), dtype=tl.float32)
    grad_y = tl.zeros((block_samples, block_rows, block_pairs), dtype=tl.float32)
    grad_z = tl.zeros((block_samples, block_rows, block_pairs), dtype=tl.float32)
    for begin in range(0, tl.max(stop - start, axis=0), block_pairs):
        slot = start[:, None] + begin + tl.arange(0, block_pairs)[None, :]
        slot_mask = row_mask[:, None] & (slot < stop[:, None])
        entry = tl.load(order_ptr + slot, mask=slot_mask, other=0)
        if wide_offsets:
            entry = entry.to(tl.int64)
        pair = entry // 2
        partner = _bounded_atom(
            tl.load(pair_indices_ptr + (entry ^ 1), mask=slot_mask, other=0),
            atoms,
            True,
        )
        active = (batch[:, None, None] < batches) & slot_mask[None, :, :]
        other_x, other_y, other_z = _coordinate_xyz(
            coordinates[:, None, None], partner[None, :, :], coordinate_layout, coordinate_negative, active
        )
        dx = row_x[:, :, None] - other_x
        dy = row_y[:, :, None] - other_y
        dz = row_z[:, :, None] - other_z
        predicted_distance = _distance_terms(dx, dy, dz)
        true_distance = _load_pair_value(
            true_distance_ptr, batch[:, None, None], pair[None, :, :], true_batch_stride, truth_layout, active
        )

        signed_error = predicted_distance - true_distance
        _score, slope = _smooth_lddt_score(tl.abs(signed_error))
        grad_predicted_distance = tl.where(active, upstream * slope * _smooth_lddt_sign(signed_error), 0.0)
        gx, gy, gz = _distance_vjp(dx, dy, dz, predicted_distance, grad_predicted_distance)
        grad_x += tl.where(active, gx, 0.0)
        grad_y += tl.where(active, gy, 0.0)
        grad_z += tl.where(active, gz, 0.0)

    tl.store(grad_predicted_ptr + coordinate_base, tl.sum(grad_x, axis=2), mask=live)
    tl.store(grad_predicted_ptr + coordinate_base + 1, tl.sum(grad_y, axis=2), mask=live)
    tl.store(grad_predicted_ptr + coordinate_base + 2, tl.sum(grad_z, axis=2), mask=live)


@triton.jit
def _smooth_lddt_sparse_backward(
    predicted_ptr,
    pair_indices_ptr,
    order_ptr,
    boundaries_ptr,
    true_distance_ptr,
    upstream_ptr,
    grad_predicted_ptr,
    total_pairs,
    atoms,
    batches,
    true_batch_stride,
    truth_layout: tl.constexpr,
    wide_offsets: tl.constexpr,
    coordinate_layout: tl.constexpr,
    coordinate_negative: tl.constexpr,
    block_pairs: tl.constexpr,
    block_rows: tl.constexpr,
    block_samples: tl.constexpr,
    feature_start=None,
    program_start=None,
) -> None:
    sample = feature_tile_id()
    if feature_start is not None:
        sample += tl.cast(feature_start, tl.int64)
    sample = sample * block_samples
    if sample >= batches:
        return
    row_pid = tl.program_id(0).to(tl.int64)
    if program_start is not None:
        row_pid += tl.cast(program_start, tl.int64)
    base = row_pid * block_rows
    _smooth_lddt_sparse_backward_rows(
        predicted_ptr,
        pair_indices_ptr,
        order_ptr,
        boundaries_ptr,
        true_distance_ptr,
        upstream_ptr,
        grad_predicted_ptr,
        total_pairs,
        atoms,
        true_batch_stride,
        truth_layout,
        wide_offsets,
        coordinate_layout,
        coordinate_negative,
        block_pairs,
        block_rows,
        block_samples,
        base,
        sample,
        batches,
    )


@triton.jit(do_not_specialize=("program_start",))
def _smooth_lddt_loss_finalize(
    accum_ptr,
    groups_ptr,
    count_groups_ptr,
    counts_ptr,
    out_ptr,
    batch,
    groups,
    block_items: tl.constexpr,
    block_groups: tl.constexpr,
    per_sample: tl.constexpr,
    return_counts: tl.constexpr,
    program_start=None,
) -> None:
    group = tl.arange(0, block_groups).to(tl.int64)
    item_lanes = tl.arange(0, block_items).to(tl.int64)
    limit = tl.cast(batch, tl.int64)
    group_limit = tl.cast(groups, tl.int64)

    if per_sample:
        tile = tl.program_id(0).to(tl.int64)
        if program_start is not None:
            tile += tl.cast(program_start, tl.int64)
        batch_offsets = tile * block_items + item_lanes
        mask = batch_offsets < limit
        valid = mask[:, None] & (group[None, :] < group_limit)
        offsets = 2 * (batch_offsets[:, None] * group_limit + group[None, :])
        numerator = tl.sum(tl.load(groups_ptr + offsets, mask=valid, other=0.0), axis=1)
        denominator = tl.sum(tl.load(groups_ptr + offsets + 1, mask=valid, other=0.0), axis=1)
        tl.store(accum_ptr + batch_offsets * 2, numerator, mask=mask)
        tl.store(accum_ptr + batch_offsets * 2 + 1, denominator, mask=mask)
        if return_counts:
            count_offsets = batch_offsets[:, None] * group_limit + group[None, :]
            counts = tl.sum(tl.load(count_groups_ptr + count_offsets, mask=valid, other=0).to(tl.int64), axis=1)
            tl.store(counts_ptr + batch_offsets, counts, mask=mask)
        score = numerator / tl.maximum(denominator, 1.0)
        tl.store(out_ptr + batch_offsets, 1.0 - score, mask=mask)
    else:
        total_score = tl.full((), 0.0, tl.float32)
        for start in range(0, limit, block_items):
            batch_offsets = start + item_lanes
            mask = batch_offsets < limit
            valid = mask[:, None] & (group[None, :] < group_limit)
            offsets = 2 * (batch_offsets[:, None] * group_limit + group[None, :])
            numerator = tl.sum(tl.load(groups_ptr + offsets, mask=valid, other=0.0), axis=1)
            denominator = tl.sum(tl.load(groups_ptr + offsets + 1, mask=valid, other=0.0), axis=1)
            tl.store(accum_ptr + batch_offsets * 2, numerator, mask=mask)
            tl.store(accum_ptr + batch_offsets * 2 + 1, denominator, mask=mask)
            if return_counts:
                count_offsets = batch_offsets[:, None] * group_limit + group[None, :]
                counts = tl.sum(tl.load(count_groups_ptr + count_offsets, mask=valid, other=0).to(tl.int64), axis=1)
                tl.store(counts_ptr + batch_offsets, counts, mask=mask)
            score = numerator / tl.maximum(denominator, 1.0)
            total_score += tl.sum(tl.where(mask, score, 0.0), axis=0)
        tl.store(out_ptr, 1.0 - total_score / batch)


@triton.jit
def _smooth_lddt_single_finalize(
    partials_ptr, counts_ptr, accum_ptr, out_ptr, num_groups, block_groups: tl.constexpr
) -> None:
    lanes = tl.arange(0, block_groups)
    valid = lanes < num_groups
    numerator = tl.sum(tl.load(partials_ptr + lanes, mask=valid, other=0.0), 0)
    count = tl.sum(tl.load(counts_ptr + lanes, mask=valid, other=0), 0).to(tl.float32)
    tl.store(accum_ptr, numerator)
    tl.store(accum_ptr + 1, count)
    tl.store(out_ptr, 1.0 - numerator / tl.maximum(count, 1.0))


@triton.jit
def _smooth_lddt_sparse_finalize(partials_ptr, out_ptr, num_groups, total_pairs, block_groups: tl.constexpr) -> None:
    lanes = tl.arange(0, block_groups)
    numerator = tl.sum(tl.load(partials_ptr + lanes, mask=lanes < num_groups, other=0.0), 0)
    score = numerator / tl.cast(total_pairs, tl.float32)
    tl.store(out_ptr, 1.0 - score)
