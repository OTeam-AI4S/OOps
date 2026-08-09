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
def _packed_structure(offsets, position, structures):
    low = tl.full((), 0, tl.int64)
    high = tl.cast(structures, tl.int64) - 1
    while low < high:
        middle = low + (high - low) // 2
        before_end = position < tl.load(offsets + middle + 1)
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
) -> None:
    pid = paged_program_id(program_start)
    if pid >= true_batches * num_aabb_tiles:
        return
    structure = pid // num_aabb_tiles
    tile_idx = pid - structure * num_aabb_tiles
    atom = tile_idx * block_aabb + tl.arange(0, block_aabb).to(tl.int64)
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
        tl.store(out + 7, 0.0)


@triton.jit
def _smooth_lddt_aabb_can_contact(aabb_ptr, structure, tile_row, tile_column, num_aabb_tiles):
    r_base = aabb_ptr + (structure * num_aabb_tiles + tile_row) * 8
    c_base = aabb_ptr + (structure * num_aabb_tiles + tile_column) * 8
    valid_r = tl.load(r_base + 7) != 0.0
    valid_c = tl.load(c_base + 7) != 0.0
    if not (valid_r & valid_c):
        return False
    cutoff_r = tl.load(r_base + 6)
    if cutoff_r <= 0.0:
        return False
    if cutoff_r >= 1e18:
        return True
    min_xr, min_yr, min_zr = tl.load(r_base), tl.load(r_base + 1), tl.load(r_base + 2)
    max_xr, max_yr, max_zr = tl.load(r_base + 3), tl.load(r_base + 4), tl.load(r_base + 5)
    min_xc, min_yc, min_zc = tl.load(c_base), tl.load(c_base + 1), tl.load(c_base + 2)
    max_xc, max_yc, max_zc = tl.load(c_base + 3), tl.load(c_base + 4), tl.load(c_base + 5)
    dx = tl.maximum(min_xr - max_xc, tl.maximum(min_xc - max_xr, 0.0))
    dy = tl.maximum(min_yr - max_yc, tl.maximum(min_yc - max_yr, 0.0))
    dz = tl.maximum(min_zr - max_zc, tl.maximum(min_zc - max_zr, 0.0))
    bound = cutoff_r * 1.0001 + 1e-4
    return (dx * dx + dy * dy + dz * dz) <= bound * bound


@triton.jit
def _smooth_lddt_point_aabb_can_contact(aabb_ptr, structure, tile_column, num_aabb_tiles, rx, ry, rz, row_cutoff):
    c_base = aabb_ptr + (structure * num_aabb_tiles + tile_column) * 8
    if tl.load(c_base + 7) == 0.0:
        return False
    max_cutoff = tl.maximum(row_cutoff, tl.load(c_base + 6))
    if max_cutoff <= 0.0:
        return False
    if max_cutoff >= 1e18:
        return True
    min_xc, min_yc, min_zc = tl.load(c_base), tl.load(c_base + 1), tl.load(c_base + 2)
    max_xc, max_yc, max_zc = tl.load(c_base + 3), tl.load(c_base + 4), tl.load(c_base + 5)
    dx = tl.maximum(min_xc - rx, tl.maximum(rx - max_xc, 0.0))
    dy = tl.maximum(min_yc - ry, tl.maximum(ry - max_yc, 0.0))
    dz = tl.maximum(min_zc - rz, tl.maximum(rz - max_zc, 0.0))
    bound = max_cutoff * 1.0001 + 1e-4
    return (dx * dx + dy * dy + dz * dz) <= bound * bound


@triton.jit
def _smooth_lddt_loss_tile_distance(coordinates, row, column, row_mask, column_mask, layout, negative: tl.constexpr):
    row_x, row_y, row_z = _coordinate_xyz(coordinates, row, layout, negative, row_mask)
    column_x, column_y, column_z = _coordinate_xyz(coordinates, column, layout, negative, column_mask)
    dx = row_x[:, None] - column_x[None, :]
    dy = row_y[:, None] - column_y[None, :]
    dz = row_z[:, None] - column_z[None, :]
    return _distance_norm(dx, dy, dz)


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
    row_mask = row < atoms
    column_mask = column < atoms
    pair_mask = row_mask[:, None] & column_mask[None, :]
    true_distance = _smooth_lddt_loss_tile_distance(true, row, column, row_mask, column_mask, layouts[1], negative[1])
    row_weight = _loss_atom_weight(weights, row, layouts[3][1], negative[2], row_mask)
    column_weight = _loss_atom_weight(weights, column, layouts[3][1], negative[2], column_mask)
    is_nucleotide = _loss_atom_weight(nucleotide, row, layouts[2][1], False, row_mask)
    cutoff = tl.where(is_nucleotide != 0.0, nucleic_acid_cutoff, other_cutoff)
    eligible = pair_mask & (row[:, None] != column[None, :]) & (true_distance < cutoff[:, None])
    if weights.dtype.element_ty == tl.int1:
        eligible &= (row_weight[:, None] != 0.0) & (column_weight[None, :] != 0.0)
    predicted_distance = _smooth_lddt_loss_tile_distance(
        predicted, row, column, row_mask, column_mask, layouts[0], negative[0]
    )
    weight = row_weight[:, None] * column_weight[None, :]
    score, _ = _smooth_lddt_score(tl.abs(true_distance - predicted_distance))
    return tl.where(eligible, weight * score, 0.0), tl.where(eligible, weight, 0.0)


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
    block_rows: tl.constexpr,
    block_columns: tl.constexpr,
    tile_rows=None,
    program_start=None,
    feature_start=None,
    packed_offsets=None,
    samples=None,
    aabb_ptr=None,
    num_aabb_tiles=0,
    use_aabb: tl.constexpr = False,
    sample_block: tl.constexpr = 1,
    count_groups_ptr=None,
) -> None:
    group = tl.program_id(0)
    if program_start is not None:
        group = group.to(tl.int64) + tl.cast(program_start, tl.int64)
    batch_tile = feature_tile_id()
    if feature_start is not None:
        batch_tile += tl.cast(feature_start, tl.int64)
    if sample_block > 1:
        base_batch = batch_tile * sample_block
        if base_batch >= batches:
            return
        structure = base_batch // repeats[0]
        true = true_ptr + structure * layouts[1][0]
        nucleotide = is_nucleotide_ptr + (base_batch // repeats[1]) * layouts[2][0]
        weights = coordinates_mask_ptr + (base_batch // repeats[2]) * layouts[3][0]
        row_offsets = tl.arange(0, block_rows)
        column_offsets = tl.arange(0, block_columns)
        sample_lanes = tl.arange(0, sample_block)
        num_acc = tl.full((sample_block,), 0.0, tl.float32)
        den_acc = tl.full((), 0.0, tl.float32)
        if count_groups_ptr is not None:
            count_acc = tl.full((), 0, tl.int64)
        for tile in tl.range(group, tiles, groups):
            tile_row = tile // tile_columns
            tile_column = tile - tile_row * tile_columns
            can_contact = True
            if use_aabb:
                can_contact = _smooth_lddt_aabb_can_contact(aabb_ptr, structure, tile_row, tile_column, num_aabb_tiles)
            if can_contact:
                row = tile_row * block_rows + row_offsets
                column = tile_column * block_columns + column_offsets
                row_mask = row < atoms
                column_mask = column < atoms
                pair_mask = row_mask[:, None] & column_mask[None, :]
                true_distance = _smooth_lddt_loss_tile_distance(
                    true, row, column, row_mask, column_mask, layouts[1], negative[1]
                )
                row_weight = _loss_atom_weight(weights, row, layouts[3][1], negative[2], row_mask)
                column_weight = _loss_atom_weight(weights, column, layouts[3][1], negative[2], column_mask)
                is_nuc = _loss_atom_weight(nucleotide, row, layouts[2][1], False, row_mask)
                cutoff = tl.where(is_nuc != 0.0, nucleic_acid_cutoff, other_cutoff)
                eligible = pair_mask & (row[:, None] != column[None, :]) & (true_distance < cutoff[:, None])
                if weights.dtype.element_ty == tl.int1:
                    eligible &= (row_weight[:, None] != 0.0) & (column_weight[None, :] != 0.0)
                if tl.max(tl.max(eligible.to(tl.int32), axis=1), axis=0) != 0:
                    pair_weight = tl.where(eligible, row_weight[:, None] * column_weight[None, :], 0.0)
                    den_acc += tl.sum(tl.sum(pair_weight, axis=1), axis=0)
                    if count_groups_ptr is not None:
                        count_acc += tl.sum(tl.sum(eligible.to(tl.int32), axis=1), axis=0).to(tl.int64)
                    for s in tl.static_range(sample_block):
                        pred_s = predicted_ptr + (base_batch + s) * layouts[0][0]
                        pred_dist = _smooth_lddt_loss_tile_distance(
                            pred_s, row, column, row_mask, column_mask, layouts[0], negative[0]
                        )
                        score_s, _ = _smooth_lddt_score(tl.abs(true_distance - pred_dist))
                        tile_num_s = tl.sum(tl.sum(tl.where(eligible, pair_weight * score_s, 0.0), axis=1), axis=0)
                        num_acc += tl.where(sample_lanes == s, tile_num_s, 0.0)
        out_batches = base_batch + sample_lanes
        out_live = out_batches < batches
        out_offsets = 2 * (out_batches * groups + group)
        tl.store(groups_ptr + out_offsets, num_acc, mask=out_live)
        tl.store(groups_ptr + out_offsets + 1, den_acc, mask=out_live)
        if count_groups_ptr is not None:
            tl.store(count_groups_ptr + out_batches * groups + group, count_acc, mask=out_live)
        return

    batch = batch_tile
    if batch >= batches:
        return
    packed_start = None
    if packed_offsets is not None:
        structure = batch // samples
        sample = batch % samples
        packed_start, atoms = _packed_atom_bounds(packed_offsets, structure)
        tile_columns = tl.maximum(1, tl.cdiv(atoms, block_columns))
        tile_rows = tl.cdiv(atoms, block_rows)
        tiles = None
    else:
        sample = batch
    predicted, true, nucleotide, weights = _loss_atom_operands(
        predicted_ptr, true_ptr, is_nucleotide_ptr, coordinates_mask_ptr, sample, layouts, repeats, packed_start
    )
    row_offsets = tl.arange(0, block_rows)
    column_offsets = tl.arange(0, block_columns)
    numerator = tl.full((block_rows, block_columns), 0, tl.float32)
    denominator = tl.full((block_rows, block_columns), 0, tl.float32)
    if count_groups_ptr is not None:
        count_acc = tl.full((), 0, tl.int64)
    if tiles is None:
        tile_row = group.to(tl.int64) // tile_columns
        tile_column = group.to(tl.int64) % tile_columns
        while tile_row < tile_rows:
            can_contact = True
            if use_aabb:
                can_contact = _smooth_lddt_aabb_can_contact(
                    aabb_ptr, sample // repeats[0], tile_row, tile_column, num_aabb_tiles
                )
            if can_contact:
                row = tile_row * block_rows + row_offsets
                column = tile_column * block_columns + column_offsets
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
                    count_acc += tl.sum(tl.sum((weight != 0.0).to(tl.int32), axis=1), axis=0).to(tl.int64)
            next_column = tile_column + groups
            tile_row += next_column // tile_columns
            tile_column = next_column % tile_columns
    else:
        for tile in tl.range(group, tiles, groups):
            tile_row = tile // tile_columns
            tile_column = tile - tile_row * tile_columns
            can_contact = True
            if use_aabb:
                can_contact = _smooth_lddt_aabb_can_contact(
                    aabb_ptr, sample // repeats[0], tile_row, tile_column, num_aabb_tiles
                )
            if can_contact:
                row = tile_row * block_rows + row_offsets
                column = tile_column * block_columns + column_offsets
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
                    count_acc += tl.sum(tl.sum((weight != 0.0).to(tl.int32), axis=1), axis=0).to(tl.int64)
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
    use_aabb: tl.constexpr = False,
) -> None:
    packed_start = None
    if packed_offsets is not None:
        output_atom = paged_program_id(program_start)
        structure = _packed_structure(packed_offsets, output_atom, structures)
        packed_start, atoms = _packed_atom_bounds(packed_offsets, structure)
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

    for s in range(0, sample_limit):
        sample = structure * sample_limit + s
        operand_sample = s if packed_offsets is not None else sample
        output_row = output_atom * sample_limit + s if packed_offsets is not None else sample * atoms + row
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

        numerator = tl.load(accum_ptr + sample * 2).to(tl.float32)
        denominator = tl.load(accum_ptr + sample * 2 + 1).to(tl.float32)
        clamped = tl.maximum(denominator, 1.0)
        if upstream_stride is None:
            upstream = tl.load(upstream_ptr).to(tl.float32)
            divisor = batch
        else:
            upstream_offset = operand_sample * upstream_stride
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

        predicted_row_x, predicted_row_y, predicted_row_z = _coordinate_xyz(predicted, row, layouts[0], negative[0])
        true_row_x, true_row_y, true_row_z = _coordinate_xyz(true, row, layouts[1], negative[1])
        row_coordinates_mask = _loss_atom_weight(weights, row, layouts[3][1], negative[2])
        row_is_nucleotide = _loss_atom_weight(nucleotide, row, layouts[2][1], False)
        row_cutoff = tl.where(row_is_nucleotide != 0.0, nucleic_acid_cutoff, other_cutoff)

        if need_grad_predicted:
            grad_predicted_x = tl.zeros((block_atoms,), dtype=tl.float32)
            grad_predicted_y = tl.zeros((block_atoms,), dtype=tl.float32)
            grad_predicted_z = tl.zeros((block_atoms,), dtype=tl.float32)
        if need_grad_true:
            grad_true_x = tl.zeros((block_atoms,), dtype=tl.float32)
            grad_true_y = tl.zeros((block_atoms,), dtype=tl.float32)
            grad_true_z = tl.zeros((block_atoms,), dtype=tl.float32)
        if need_grad_coordinates_mask:
            grad_mask = tl.zeros((block_atoms,), dtype=tl.float32)

        if use_aabb:
            row_finite = _finite_xyz(true_row_x, true_row_y, true_row_z)
            if weights.dtype.element_ty == tl.int1:
                row_finite &= row_coordinates_mask != 0.0

        for start in range(0, atom_limit, block_atoms):
            can_contact = True
            if use_aabb:
                can_contact = row_finite
                if can_contact:
                    can_contact = _smooth_lddt_point_aabb_can_contact(
                        aabb_ptr,
                        operand_sample // repeats[0],
                        start // block_atoms,
                        num_aabb_tiles,
                        true_row_x,
                        true_row_y,
                        true_row_z,
                        row_cutoff,
                    )
            if can_contact:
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
                        predicted, column, layouts[0], negative[0], column_mask
                    )
                    predicted_delta_x = predicted_row_x - predicted_column_x
                    predicted_delta_y = predicted_row_y - predicted_column_y
                    predicted_delta_z = predicted_row_z - predicted_column_z
                    predicted_distance = _distance_terms(predicted_delta_x, predicted_delta_y, predicted_delta_z)
                    directions = selects_forward.to(tl.float32) + selects_reverse.to(tl.float32)
                    pair_weight = row_coordinates_mask * column_coordinates_mask * directions

                    signed_error = true_distance - predicted_distance
                    score, slope = _smooth_lddt_score(tl.abs(signed_error))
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
                        grad_predicted_x += tl.where(eligible, gx, 0.0)
                        grad_predicted_y += tl.where(eligible, gy, 0.0)
                        grad_predicted_z += tl.where(eligible, gz, 0.0)
                    if need_grad_true:
                        grad_true_distance = (grad_numerator * pair_weight) * slope * error_sign
                        gx, gy, gz = _distance_vjp(true_dx, true_dy, true_dz, true_distance, grad_true_distance)
                        grad_true_x += tl.where(eligible, gx, 0.0)
                        grad_true_y += tl.where(eligible, gy, 0.0)
                        grad_true_z += tl.where(eligible, gz, 0.0)
                    if need_grad_coordinates_mask:
                        contribution = mask_gain * (mask_mean - score) * column_coordinates_mask * directions
                        grad_mask += tl.where(eligible, contribution, 0.0)

        if need_grad_predicted:
            tl.store(grad_predicted_ptr + output_row * 3, tl.sum(grad_predicted_x, axis=0))
            tl.store(grad_predicted_ptr + output_row * 3 + 1, tl.sum(grad_predicted_y, axis=0))
            tl.store(grad_predicted_ptr + output_row * 3 + 2, tl.sum(grad_predicted_z, axis=0))
        if need_grad_true:
            tx = tl.sum(grad_true_x, axis=0)
            ty = tl.sum(grad_true_y, axis=0)
            tz = tl.sum(grad_true_z, axis=0)
            if shared_true:
                shared_true_x += tx
                shared_true_y += ty
                shared_true_z += tz
            else:
                tl.store(grad_true_ptr + output_row * 3, tx)
                tl.store(grad_true_ptr + output_row * 3 + 1, ty)
                tl.store(grad_true_ptr + output_row * 3 + 2, tz)
        if need_grad_coordinates_mask:
            gm = tl.sum(grad_mask, axis=0)
            if shared_mask:
                shared_mask_grad += gm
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
    total_pairs,
    pairs_per_batch,
    atoms,
    num_tiles,
    num_groups,
    truth_batched: tl.constexpr,
    predicted_layout: tl.constexpr,
    predicted_negative: tl.constexpr,
    true_layout: tl.constexpr,
    true_negative: tl.constexpr,
    mask_strides: tl.constexpr,
    block_pairs: tl.constexpr,
) -> None:
    total_pairs = tl.cast(total_pairs, tl.int64)
    pairs_per_batch = tl.cast(pairs_per_batch, tl.int64)
    atoms = tl.cast(atoms, tl.int64)
    num_tiles = tl.cast(num_tiles, tl.int64)
    num_groups = tl.cast(num_groups, tl.int64)
    group = tl.program_id(0).to(tl.int64)
    lanes = tl.arange(0, block_pairs).to(tl.int64)
    numerator_acc = tl.full((), 0.0, tl.float32)
    count_acc = tl.full((), 0, tl.int64)
    for pair_pid in tl.range(group, num_tiles, num_groups):
        pair_offsets = pair_pid * block_pairs + lanes
        row_mask = pair_offsets < total_pairs
        batch = pair_offsets // pairs_per_batch
        pair = pair_offsets - batch * pairs_per_batch
        row = pair // atoms
        column = pair - row * atoms
        mask_offset = pair
        if mask_strides is not None:
            mask_offset = row * mask_strides[0] + column * mask_strides[1]
        mask_value = tl.load(mask_ptr + mask_offset, mask=row_mask, other=0) != 0
        active = row_mask & mask_value
        predicted = _coordinate_batch(predicted_ptr, batch, atoms, predicted_layout)
        truth = _coordinate_batch(true_ptr, batch, atoms, true_layout) if truth_batched else true_ptr
        predicted_delta_x, predicted_delta_y, predicted_delta_z = _coordinate_delta(
            predicted, row, column, predicted_layout, predicted_negative, active
        )
        true_dx, true_dy, true_dz = _coordinate_delta(truth, row, column, true_layout, true_negative, active)
        predicted_distance = _distance_norm(predicted_delta_x, predicted_delta_y, predicted_delta_z)
        true_distance = _distance_norm(true_dx, true_dy, true_dz)
        distance_difference = tl.abs(true_distance - predicted_distance)
        score = (
            tl.sigmoid(0.5 - distance_difference)
            + tl.sigmoid(1.0 - distance_difference)
            + tl.sigmoid(2.0 - distance_difference)
            + tl.sigmoid(4.0 - distance_difference)
        ) * 0.25
        numerator_acc += tl.sum(tl.where(active, score, 0.0), axis=0)
        count_acc += tl.sum(active.to(tl.int64), axis=0)
    tl.store(partials_ptr + group, numerator_acc)
    tl.store(counts_ptr + group, count_acc)


@triton.jit
def _smooth_lddt_mask_backward(
    predicted_ptr,
    true_ptr,
    mask_ptr,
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
    feature_start=None,
    program_start=None,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    if program_start is not None:
        row += tl.cast(program_start, tl.int64)
    if row >= atoms:
        return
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
            shared_true_x = tl.full((), 0.0, tl.float32)
            shared_true_y = tl.full((), 0.0, tl.float32)
            shared_true_z = tl.full((), 0.0, tl.float32)

    for sample in range(sample_begin, sample_end):
        predicted = _coordinate_batch(predicted_ptr, sample, atoms, predicted_layout)
        truth = _coordinate_batch(true_ptr, sample, atoms, true_layout) if truth_batched else true_ptr
        predicted_row_x, predicted_row_y, predicted_row_z = _coordinate_xyz(
            predicted, row, predicted_layout, predicted_negative
        )
        true_row_x, true_row_y, true_row_z = _coordinate_xyz(truth, row, true_layout, true_negative)

        if need_grad_predicted:
            grad_predicted_x = tl.zeros((block_atoms,), dtype=tl.float32)
            grad_predicted_y = tl.zeros((block_atoms,), dtype=tl.float32)
            grad_predicted_z = tl.zeros((block_atoms,), dtype=tl.float32)
        if need_grad_true:
            grad_true_x = tl.zeros((block_atoms,), dtype=tl.float32)
            grad_true_y = tl.zeros((block_atoms,), dtype=tl.float32)
            grad_true_z = tl.zeros((block_atoms,), dtype=tl.float32)

        for start in range(0, atoms, block_atoms):
            column = tl.arange(0, block_atoms).to(tl.int64) + start
            column_mask = column < atoms
            forward_selected = (
                tl.load(mask_ptr + row * mask_row_stride + column * mask_column_stride, column_mask, 0) != 0
            )
            reverse_selected = (
                tl.load(mask_ptr + column * mask_row_stride + row * mask_column_stride, column_mask, 0) != 0
            )
            selected = forward_selected | reverse_selected
            pair_weight = tl.where(forward_selected, 1.0, 0.0) + tl.where(reverse_selected, 1.0, 0.0)
            pair_weight = pair_weight * tl.where(column_mask, 1.0, 0.0)

            predicted_column_x, predicted_column_y, predicted_column_z = _coordinate_xyz(
                predicted, column, predicted_layout, predicted_negative, column_mask
            )
            true_column_x, true_column_y, true_column_z = _coordinate_xyz(
                truth, column, true_layout, true_negative, column_mask
            )

            predicted_delta_x = predicted_row_x - predicted_column_x
            predicted_delta_y = predicted_row_y - predicted_column_y
            predicted_delta_z = predicted_row_z - predicted_column_z
            true_dx = true_row_x - true_column_x
            true_dy = true_row_y - true_column_y
            true_dz = true_row_z - true_column_z
            predicted_distance = _distance_terms(predicted_delta_x, predicted_delta_y, predicted_delta_z)
            true_distance = _distance_terms(true_dx, true_dy, true_dz)

            signed_error = true_distance - predicted_distance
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

        grad_base = (sample * atoms + row) * 3
        if need_grad_predicted:
            tl.store(grad_predicted_ptr + grad_base, tl.sum(grad_predicted_x, axis=0))
            tl.store(grad_predicted_ptr + grad_base + 1, tl.sum(grad_predicted_y, axis=0))
            tl.store(grad_predicted_ptr + grad_base + 2, tl.sum(grad_predicted_z, axis=0))
        if need_grad_true:
            tx = tl.sum(grad_true_x, axis=0)
            ty = tl.sum(grad_true_y, axis=0)
            tz = tl.sum(grad_true_z, axis=0)
            if truth_batched:
                tl.store(grad_true_ptr + grad_base, tx)
                tl.store(grad_true_ptr + grad_base + 1, ty)
                tl.store(grad_true_ptr + grad_base + 2, tz)
            else:
                shared_true_x += tx
                shared_true_y += ty
                shared_true_z += tz

    if need_grad_true:
        if not truth_batched:
            tl.store(grad_true_ptr + row * 3, shared_true_x)
            tl.store(grad_true_ptr + row * 3 + 1, shared_true_y)
            tl.store(grad_true_ptr + row * 3 + 2, shared_true_z)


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
    score = (
        tl.sigmoid(0.5 - distance_difference)
        + tl.sigmoid(1.0 - distance_difference)
        + tl.sigmoid(2.0 - distance_difference)
        + tl.sigmoid(4.0 - distance_difference)
    ) * 0.25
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
    total_pairs = tl.cast(total_pairs, tl.int64)
    pairs = tl.cast(pairs, tl.int64)
    atoms = tl.cast(atoms, tl.int64)
    num_tiles = tl.cast(num_tiles, tl.int64)
    num_groups = tl.cast(num_groups, tl.int64)
    group = tl.program_id(0).to(tl.int64)
    score_acc = tl.full((), 0.0, tl.float32)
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
            True,
            coordinate_layout,
            coordinate_negative,
            block_pairs,
        )
        score_acc += tl.sum(tile_scores, axis=0)
    tl.store(partials_ptr + group, score_acc)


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
    row_base,
    batch,
) -> None:
    row = row_base + tl.arange(0, block_rows)
    row_mask = row < atoms
    coordinate_base = batch * atoms * 3
    coordinates = _coordinate_batch(predicted_ptr, batch, atoms, coordinate_layout)
    row_x, row_y, row_z = _coordinate_xyz(coordinates, row, coordinate_layout, coordinate_negative, row_mask)
    start = tl.load(boundaries_ptr + row, mask=row_mask, other=0)
    stop = tl.load(boundaries_ptr + row + 1, mask=row_mask, other=0)
    if wide_offsets:
        start = start.to(tl.int64)
        stop = stop.to(tl.int64)
    upstream = -tl.load(upstream_ptr).to(tl.float32) / total_pairs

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
            True,
        )
        other_x, other_y, other_z = _coordinate_xyz(
            coordinates, partner, coordinate_layout, coordinate_negative, slot_mask
        )
        dx = row_x[:, None] - other_x
        dy = row_y[:, None] - other_y
        dz = row_z[:, None] - other_z
        predicted_distance = _distance_terms(dx, dy, dz)
        true_distance = _load_pair_value(true_distance_ptr, batch, pair, true_batch_stride, truth_layout, slot_mask)

        signed_error = predicted_distance - true_distance
        _score, slope = _smooth_lddt_score(tl.abs(signed_error))
        grad_predicted_distance = tl.where(slot_mask, upstream * slope * _smooth_lddt_sign(signed_error), 0.0)
        gx, gy, gz = _distance_vjp(dx, dy, dz, predicted_distance, grad_predicted_distance)
        grad_x += tl.where(slot_mask, gx, 0.0)
        grad_y += tl.where(slot_mask, gy, 0.0)
        grad_z += tl.where(slot_mask, gz, 0.0)

    tl.store(grad_predicted_ptr + coordinate_base + row * 3, tl.sum(grad_x, axis=1), mask=row_mask)
    tl.store(grad_predicted_ptr + coordinate_base + row * 3 + 1, tl.sum(grad_y, axis=1), mask=row_mask)
    tl.store(grad_predicted_ptr + coordinate_base + row * 3 + 2, tl.sum(grad_z, axis=1), mask=row_mask)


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
        base,
        sample,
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
