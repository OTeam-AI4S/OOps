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
def _packed_structure(offsets, position, structures):
    low = tl.full((), 0, tl.int64)
    # Search the exclusive ends, with position already below the final end.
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
def _dense_xyz(coordinates, atom, layout, negative: tl.constexpr, mask=True):
    base = coordinates + atom.to(tl.int64) * layout[1]
    channel_stride = tl.cast(layout[2], tl.int64)
    x = tl.load(base, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(base + channel_stride, mask=mask, other=0.0).to(tl.float32)
    z = tl.load(base + 2 * channel_stride, mask=mask, other=0.0).to(tl.float32)
    if negative:
        return -x, -y, -z
    return x, y, z


@triton.jit
def _loss_atom_weight(weights, atom, stride, negative: tl.constexpr, mask=True):
    weight = tl.load(weights + atom.to(tl.int64) * stride, mask=mask, other=0.0).to(tl.float32)
    return -weight if negative else weight


@triton.jit(do_not_specialize=("row_start", "column_start", "feature_start", "samples", "program_start"))
def _smooth_lddt_loss_accumulate(
    predicted_ptr,
    true_ptr,
    is_nucleotide_ptr,
    coordinates_mask_ptr,
    accum_ptr,
    pairs_per_batch,
    atoms,
    batches,
    layouts,
    repeats: tl.constexpr,
    negative: tl.constexpr,
    nucleic_acid_cutoff: tl.constexpr,
    other_cutoff: tl.constexpr,
    block_pairs: tl.constexpr,
    row_start=None,
    column_start=None,
    feature_start=None,
    packed_offsets=None,
    packed_tile_offsets=None,
    samples=None,
    program_start=None,
) -> None:
    packed_start = None
    if packed_offsets is not None:
        program = paged_program_id(program_start)
        tile = program // samples
        structure = _packed_structure(packed_tile_offsets, tile, batches // samples)
        sample = program % samples
        batch = structure * samples + sample
        tile -= tl.load(packed_tile_offsets + structure)
        packed_start, atoms = _packed_atom_bounds(packed_offsets, structure)
    else:
        tile = tl.program_id(0).to(tl.int64)
        batch = feature_tile_id()
        if feature_start is not None:
            batch += tl.cast(feature_start, tl.int64)
        if batch >= batches:
            return
        sample = batch
    pair_offsets = tile * block_pairs + tl.arange(0, block_pairs)
    if row_start is None:
        row = pair_offsets // atoms
        column = pair_offsets - row * atoms
        pair_mask = row < atoms if packed_offsets is not None else pair_offsets < pairs_per_batch
    else:
        pair_offsets += tl.cast(column_start, tl.int64)
        row = tl.cast(row_start, tl.int64) + pair_offsets // atoms
        column = pair_offsets % atoms
        pair_mask = row < atoms
    predicted, true, nucleotide, weights = _loss_atom_operands(
        predicted_ptr, true_ptr, is_nucleotide_ptr, coordinates_mask_ptr, sample, layouts, repeats, packed_start
    )
    predicted_row_x, predicted_row_y, predicted_row_z = _dense_xyz(predicted, row, layouts[0], negative[0], pair_mask)
    predicted_column_x, predicted_column_y, predicted_column_z = _dense_xyz(
        predicted, column, layouts[0], negative[0], pair_mask
    )
    true_row_x, true_row_y, true_row_z = _dense_xyz(true, row, layouts[1], negative[1], pair_mask)
    true_column_x, true_column_y, true_column_z = _dense_xyz(true, column, layouts[1], negative[1], pair_mask)

    predicted_delta_x = predicted_row_x - predicted_column_x
    predicted_delta_y = predicted_row_y - predicted_column_y
    predicted_delta_z = predicted_row_z - predicted_column_z
    true_dx = true_row_x - true_column_x
    true_dy = true_row_y - true_column_y
    true_dz = true_row_z - true_column_z
    predicted_distance = _distance_norm(predicted_delta_x, predicted_delta_y, predicted_delta_z)
    true_distance = _distance_norm(true_dx, true_dy, true_dz)

    row_coordinates_weight = _loss_atom_weight(weights, row, layouts[3][1], negative[2], pair_mask)
    column_coordinates_weight = _loss_atom_weight(weights, column, layouts[3][1], negative[2], pair_mask)
    is_nucleotide = _loss_atom_weight(nucleotide, row, layouts[2][1], False, pair_mask)
    cutoff = tl.where(is_nucleotide != 0.0, nucleic_acid_cutoff, other_cutoff)
    eligible = pair_mask & (row != column) & (true_distance < cutoff)
    if weights.dtype.element_ty == tl.int1:
        eligible &= (row_coordinates_weight != 0.0) & (column_coordinates_weight != 0.0)
    weight = row_coordinates_weight * column_coordinates_weight

    distance_difference = tl.abs(true_distance - predicted_distance)
    score, _ = _smooth_lddt_score(distance_difference)
    numerator = tl.sum(tl.where(eligible, score * weight, 0.0), axis=0)
    denominator = tl.sum(tl.where(eligible, weight, 0.0), axis=0)
    tl.atomic_add(accum_ptr + batch * 2, numerator, sem="relaxed")
    tl.atomic_add(accum_ptr + batch * 2 + 1, denominator, sem="relaxed")


@triton.jit
def _smooth_lddt_loss_tile_distance(coordinates, row, column, row_mask, column_mask, layout, negative: tl.constexpr):
    row_x, row_y, row_z = _dense_xyz(coordinates, row, layout, negative, row_mask)
    column_x, column_y, column_z = _dense_xyz(coordinates, column, layout, negative, column_mask)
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
    predicted_distance = _smooth_lddt_loss_tile_distance(
        predicted, row, column, row_mask, column_mask, layouts[0], negative[0]
    )
    true_distance = _smooth_lddt_loss_tile_distance(true, row, column, row_mask, column_mask, layouts[1], negative[1])
    row_weight = _loss_atom_weight(weights, row, layouts[3][1], negative[2], row_mask)
    column_weight = _loss_atom_weight(weights, column, layouts[3][1], negative[2], column_mask)
    is_nucleotide = _loss_atom_weight(nucleotide, row, layouts[2][1], False, row_mask)
    cutoff = tl.where(is_nucleotide != 0.0, nucleic_acid_cutoff, other_cutoff)
    eligible = pair_mask & (row[:, None] != column[None, :]) & (true_distance < cutoff[:, None])
    if weights.dtype.element_ty == tl.int1:
        eligible &= (row_weight[:, None] != 0.0) & (column_weight[None, :] != 0.0)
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
) -> None:
    group = tl.program_id(0)
    if program_start is not None:
        group = group.to(tl.int64) + tl.cast(program_start, tl.int64)
    batch = feature_tile_id()
    if feature_start is not None:
        batch += tl.cast(feature_start, tl.int64)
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
    if tiles is None:
        tile_row = group.to(tl.int64) // tile_columns
        tile_column = group.to(tl.int64) % tile_columns
        while tile_row < tile_rows:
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
            next_column = tile_column + groups
            tile_row += next_column // tile_columns
            tile_column = next_column % tile_columns
    else:
        for tile in tl.range(group, tiles, groups):
            tile_row = tile // tile_columns
            tile_column = tile - tile_row * tile_columns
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
    output = groups_ptr + 2 * (batch * groups + group)
    tl.store(output, tl.sum(tl.sum(numerator, axis=1), axis=0))
    tl.store(output + 1, tl.sum(tl.sum(denominator, axis=1), axis=0))


@triton.jit(
    do_not_specialize=("program_start", "feature_start", "grad_out_stride", "grad_out_structure_stride", "samples")
)
def _smooth_lddt_loss_backward(
    predicted_ptr,
    true_ptr,
    is_nucleotide_ptr,
    coordinates_mask_ptr,
    accum_ptr,
    grad_out_ptr,
    grad_predicted_ptr,
    grad_true_ptr,
    grad_coordinates_mask_ptr,
    atoms,
    batch,
    grad_out_stride,
    grad_out_negative: tl.constexpr,
    layouts,
    repeats: tl.constexpr,
    negative: tl.constexpr,
    nucleic_acid_cutoff: tl.constexpr,
    other_cutoff: tl.constexpr,
    need_grad_predicted: tl.constexpr,
    need_grad_true: tl.constexpr,
    need_grad_coordinates_mask: tl.constexpr,
    block_atoms: tl.constexpr,
    wide_atoms: tl.constexpr = False,
    program_start=None,
    feature_start=None,
    packed_offsets=None,
    samples=None,
    grad_out_structure_stride=None,
) -> None:
    packed_start = None
    if packed_offsets is not None:
        output_row = paged_program_id(program_start)
        atom = output_row // samples
        structure = _packed_structure(packed_offsets, atom, batch // samples)
        sample_in_structure = output_row % samples
        sample = structure * samples + sample_in_structure
        packed_start, atoms = _packed_atom_bounds(packed_offsets, structure)
        row = atom - packed_start
    else:
        row = paged_program_id(program_start)
        sample = feature_tile_id()
        if feature_start is not None:
            sample += tl.cast(feature_start, tl.int64)
        if sample >= batch:
            return
        sample_in_structure = sample
        output_row = sample * atoms + row
    predicted, true, nucleotide, weights = _loss_atom_operands(
        predicted_ptr,
        true_ptr,
        is_nucleotide_ptr,
        coordinates_mask_ptr,
        sample_in_structure,
        layouts,
        repeats,
        packed_start,
    )

    # clamp_min(..., 1) propagates the denominator gradient at equality.
    numerator = tl.load(accum_ptr + sample * 2).to(tl.float32)
    denominator = tl.load(accum_ptr + sample * 2 + 1).to(tl.float32)
    clamped = tl.maximum(denominator, 1.0)
    if grad_out_stride is None:
        upstream = tl.load(grad_out_ptr).to(tl.float32)
        divisor = batch
    else:
        grad_out_offset = sample_in_structure * grad_out_stride
        if packed_offsets is not None:
            grad_out_offset += structure * grad_out_structure_stride
        upstream = tl.load(grad_out_ptr + grad_out_offset).to(tl.float32)
        divisor = 1
    if grad_out_negative:
        upstream = negate_float_bits(upstream)
    grad_numerator = -upstream / (divisor * clamped)
    if need_grad_coordinates_mask:
        inverse_count = tl.div_rn(1.0, clamped)
        mask_gain = upstream * inverse_count / divisor
        mask_mean = tl.where(denominator >= 1.0, numerator * inverse_count, 0.0)

    predicted_row_x, predicted_row_y, predicted_row_z = _dense_xyz(predicted, row, layouts[0], negative[0])
    true_row_x, true_row_y, true_row_z = _dense_xyz(true, row, layouts[1], negative[1])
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

    atom_limit = tl.cast(atoms, tl.int64) if wide_atoms else atoms
    for start in range(0, atom_limit, block_atoms):
        column = tl.arange(0, block_atoms).to(tl.int64) + start
        column_mask = column < atoms
        predicted_column_x, predicted_column_y, predicted_column_z = _dense_xyz(
            predicted, column, layouts[0], negative[0], column_mask
        )
        true_column_x, true_column_y, true_column_z = _dense_xyz(true, column, layouts[1], negative[1], column_mask)
        column_coordinates_mask = _loss_atom_weight(weights, column, layouts[3][1], negative[2], column_mask)
        column_is_nucleotide = _loss_atom_weight(nucleotide, column, layouts[2][1], False, column_mask)

        predicted_delta_x = predicted_row_x - predicted_column_x
        predicted_delta_y = predicted_row_y - predicted_column_y
        predicted_delta_z = predicted_row_z - predicted_column_z
        true_dx = true_row_x - true_column_x
        true_dy = true_row_y - true_column_y
        true_dz = true_row_z - true_column_z
        predicted_distance, predicted_length, predicted_scale = _distance_terms(
            predicted_delta_x, predicted_delta_y, predicted_delta_z
        )
        true_distance, true_length, true_scale = _distance_terms(true_dx, true_dy, true_dz)

        # Cutoffs use the row atom, so pair weights can be asymmetric.
        column_cutoff = tl.where(column_is_nucleotide != 0.0, nucleic_acid_cutoff, other_cutoff)
        available = column_mask & (column != row)
        if weights.dtype.element_ty == tl.int1:
            available &= (row_coordinates_mask != 0.0) & (column_coordinates_mask != 0.0)
        selects_forward = available & (true_distance < row_cutoff)
        selects_reverse = available & (true_distance < column_cutoff)
        eligible = selects_forward | selects_reverse
        directions = selects_forward.to(tl.float32) + selects_reverse.to(tl.float32)
        pair_weight = row_coordinates_mask * column_coordinates_mask * directions

        signed_error = true_distance - predicted_distance
        score, slope = _smooth_lddt_score(tl.abs(signed_error))
        error_sign = _smooth_lddt_sign(signed_error)
        # d|true - predicted|/d predicted = -sign; d/d true = +sign.
        if need_grad_predicted:
            grad_predicted_distance = -(grad_numerator * pair_weight) * slope * error_sign
            gx, gy, gz = _distance_vjp(
                predicted_delta_x,
                predicted_delta_y,
                predicted_delta_z,
                predicted_length,
                predicted_scale,
                grad_predicted_distance,
            )
            grad_predicted_x += tl.where(eligible, gx, 0.0)
            grad_predicted_y += tl.where(eligible, gy, 0.0)
            grad_predicted_z += tl.where(eligible, gz, 0.0)
        if need_grad_true:
            grad_true_distance = (grad_numerator * pair_weight) * slope * error_sign
            gx, gy, gz = _distance_vjp(true_dx, true_dy, true_dz, true_length, true_scale, grad_true_distance)
            grad_true_x += tl.where(eligible, gx, 0.0)
            grad_true_y += tl.where(eligible, gy, 0.0)
            grad_true_z += tl.where(eligible, gz, 0.0)
        # Mask VJP includes both numerator and denominator terms.
        if need_grad_coordinates_mask:
            contribution = mask_gain * (mask_mean - score) * column_coordinates_mask * directions
            grad_mask += tl.where(eligible, contribution, 0.0)

    if need_grad_predicted:
        tl.store(grad_predicted_ptr + output_row * 3, tl.sum(grad_predicted_x, axis=0))
        tl.store(grad_predicted_ptr + output_row * 3 + 1, tl.sum(grad_predicted_y, axis=0))
        tl.store(grad_predicted_ptr + output_row * 3 + 2, tl.sum(grad_predicted_z, axis=0))
    if need_grad_true:
        tl.store(grad_true_ptr + output_row * 3, tl.sum(grad_true_x, axis=0))
        tl.store(grad_true_ptr + output_row * 3 + 1, tl.sum(grad_true_y, axis=0))
        tl.store(grad_true_ptr + output_row * 3 + 2, tl.sum(grad_true_z, axis=0))
    if need_grad_coordinates_mask:
        tl.store(grad_coordinates_mask_ptr + output_row, tl.sum(grad_mask, axis=0))


@triton.jit(do_not_specialize=("program_start",))
def _smooth_lddt_loss_finalize_tiles(
    accum_ptr,
    partials_ptr,
    out_ptr,
    batch,
    single_partial: tl.constexpr,
    block_items: tl.constexpr,
    groups_ptr,
    groups,
    block_groups: tl.constexpr,
    per_sample: tl.constexpr,
    program_start=None,
) -> None:
    tile = tl.program_id(0).to(tl.int64)
    if program_start is not None:
        tile += tl.cast(program_start, tl.int64)
    batch_offsets = tile * block_items + tl.arange(0, block_items)
    mask = batch_offsets < batch
    if block_groups > 1:
        group = tl.arange(0, block_groups)
        offsets = 2 * (batch_offsets[:, None] * groups + group[None, :])
        valid = mask[:, None] & (group[None, :] < groups)
        numerator = tl.sum(tl.load(groups_ptr + offsets, mask=valid, other=0.0), axis=1)
        denominator = tl.sum(tl.load(groups_ptr + offsets + 1, mask=valid, other=0.0), axis=1)
        tl.store(accum_ptr + batch_offsets * 2, numerator, mask=mask)
        tl.store(accum_ptr + batch_offsets * 2 + 1, denominator, mask=mask)
    else:
        numerator = tl.load(accum_ptr + batch_offsets * 2, mask=mask, other=0.0)
        denominator = tl.load(accum_ptr + batch_offsets * 2 + 1, mask=mask, other=1.0)
    score = numerator / tl.maximum(denominator, 1.0)
    if per_sample:
        tl.store(out_ptr + batch_offsets, 1.0 - score, mask=mask)
    else:
        total = tl.sum(tl.where(mask, score, 0.0), axis=0)
        if single_partial:
            tl.store(out_ptr, 1.0 - total / batch)
        else:
            tl.store(partials_ptr + tile, total)


@triton.jit
def _smooth_lddt_loss_finalize_partials(
    partials_ptr,
    out_ptr,
    batch,
    num_partials,
    block_partials: tl.constexpr,
) -> None:
    offsets = tl.arange(0, block_partials).to(tl.int64)
    totals = tl.full((block_partials,), 0.0, tl.float32)
    for start in range(0, tl.cast(num_partials, tl.int64), block_partials):
        positions = start + offsets
        totals += tl.load(partials_ptr + positions, mask=positions < num_partials, other=0.0)
    mean_score = tl.sum(totals, axis=0) / batch
    tl.store(out_ptr, 1.0 - mean_score)


__all__ = [
    "_smooth_lddt_loss_accumulate",
    "_smooth_lddt_loss_backward",
    "_smooth_lddt_loss_finalize_partials",
    "_smooth_lddt_loss_finalize_tiles",
]
