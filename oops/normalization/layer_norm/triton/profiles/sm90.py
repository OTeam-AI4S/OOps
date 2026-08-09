# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass, replace

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector
from oops.core.math import ceil_div
from oops.runtime import HALF_DTYPES

from ..schedule import (
    AFFINE_PARTIAL_ROWS_PER_PARTITION,
    PORTABLE_POLICY,
    BackwardWidthBand,
    LayerNormLaunchPolicy,
    LayerNormProblem,
    _backward_grid_block_rows,
)

_HALF_COLUMNS_PER_VECTOR = 8
_MAX_AFFINE_PARTITIONS = 4


@dataclass(frozen=True, slots=True)
class _PackedAffineBackwardRule:
    config: LayerNormLaunchPolicy

    def can_implement(self, problem: LayerNormProblem) -> bool:
        if not problem.packed_full_backward or problem.dtype not in HALF_DTYPES:
            return False
        block_columns = problem.block_columns
        # Require a vector-aligned row pitch and fill most of the padded column
        # tile. The bands bound the per-CTA footprint.
        return (
            32 <= block_columns <= 256
            and problem.num_columns % _HALF_COLUMNS_PER_VECTOR == 0
            and 4 * problem.num_columns >= 3 * block_columns
        )

    def is_preferred(self, problem: LayerNormProblem) -> bool:
        if not self.can_implement(problem):
            return False
        block_rows = _backward_grid_block_rows(self.config, problem.block_columns)
        partial_rows = ceil_div(problem.num_rows, block_rows)
        # Keep enough CTAs for the full tile and bound the affine reduction grid.
        return (
            problem.num_rows >= block_rows * self.config.backward_min_programs
            and partial_rows <= _MAX_AFFINE_PARTITIONS * AFFINE_PARTIAL_ROWS_PER_PARTITION
        )


_DEFAULT = replace(
    PORTABLE_POLICY, backward_reduce_block_rows=128, backward_reduce_block_columns=8, backward_reduce_num_warps=8
)
_POLICY = replace(
    _DEFAULT,
    backward_width_bands=(
        BackwardWidthBand(max_block_columns=64, block_rows=64),
        BackwardWidthBand(max_block_columns=128, block_rows=32),
        BackwardWidthBand(max_block_columns=None, block_rows=16),
    ),
    backward_min_programs=128,
    backward_tile_elements=None,
)
_PROFILE = LaunchProfileDelta[LayerNormProblem, LayerNormLaunchPolicy](
    default=_DEFAULT, rules=(_PackedAffineBackwardRule(_POLICY),)
)
BACKWARD_TARGETS = (TargetProfile(TargetSelector(backend="cuda", architectures=("sm90",)), _PROFILE),)
