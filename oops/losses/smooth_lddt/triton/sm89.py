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

import torch
from torch import Tensor

from oops.core._math import _ceil_div
from oops.runtime import INT32_MAX
from oops.runtime.cuda import MAX_FEATURE_TILES, feature_grid

from . import generic, kernel
from .schedule import SmoothLddtDensePlan

_DENSE_TILE_ROWS = 8
_DENSE_TILE_COLUMNS = 32
_DENSE_MAX_GROUPS = 1024
_DENSE_GROUP_BYTES = 256 * 1024


def accumulate_dense(
    predicted_coordinates: Tensor,
    true_coordinates: Tensor,
    is_nucleotide: Tensor,
    coordinates_mask: Tensor,
    plan: SmoothLddtDensePlan,
    nucleic_acid_cutoff: float,
    other_cutoff: float,
    multiplicity: int,
    *,
    packed_offsets: Tensor | None = None,
    packed_samples: int = 0,
    packed_layout: tuple[tuple[tuple[int, ...], ...], tuple[int, ...], tuple[bool, ...]] | None = None,
) -> tuple[Tensor, Tensor, int]:
    batch, atoms = int(plan.problem.batch), int(plan.problem.atoms)
    tile_columns = _ceil_div(atoms, _DENSE_TILE_COLUMNS)
    tile_rows = _ceil_div(atoms, _DENSE_TILE_ROWS)
    tiles = tile_rows * tile_columns
    # Two float32 sums per group. One group can write directly to the saved accumulator.
    groups = min(tiles, _DENSE_MAX_GROUPS, max(1, _DENSE_GROUP_BYTES // (8 * batch)))
    accum = torch.empty((batch, 2), device=predicted_coordinates.device, dtype=torch.float32)
    partials = (
        accum
        if groups == 1
        else torch.empty((batch, groups, 2), device=predicted_coordinates.device, dtype=torch.float32)
    )
    # The row/column iterator preserves each group's stride without a signed flat bound.
    wide_tiles = tiles > INT32_MAX - groups
    entry = kernel._smooth_lddt_loss_accumulate_groups
    layouts = (
        generic._dense_operand_layout(
            predicted_coordinates, true_coordinates, is_nucleotide, coordinates_mask, multiplicity
        )
        if packed_layout is None
        else packed_layout
    )
    operands = (
        predicted_coordinates,
        true_coordinates,
        is_nucleotide,
        coordinates_mask,
        partials,
        atoms,
        batch,
        tile_columns,
        None if wide_tiles else tiles,
        groups,
        *layouts,
        nucleic_acid_cutoff,
        other_cutoff,
        _DENSE_TILE_ROWS,
        _DENSE_TILE_COLUMNS,
    )
    if wide_tiles:
        operands += (tile_rows,)
    if packed_offsets is not None:
        launch_options = {"packed_offsets": packed_offsets, "samples": packed_samples}
    else:
        launch_options = {}
    if batch <= MAX_FEATURE_TILES:
        entry[feature_grid(groups, batch)](*operands, num_warps=4, **launch_options)
    else:
        first_page = feature_grid(groups, MAX_FEATURE_TILES)
        generic._launch_atom_rows(entry, first_page, batch, *operands, num_warps=4, **launch_options)
    return accum, partials, groups
