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

from dataclasses import dataclass, replace

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector
from oops.core._math import _ceil_div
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
        partial_rows = _ceil_div(problem.num_rows, block_rows)
        # Keep enough CTAs for the full tile and bound the affine reduction grid.
        return (
            problem.num_rows >= block_rows * self.config.backward_min_programs
            and partial_rows <= _MAX_AFFINE_PARTITIONS * AFFINE_PARTIAL_ROWS_PER_PARTITION
        )


_POLICY = replace(
    PORTABLE_POLICY,
    backward_width_bands=(
        BackwardWidthBand(max_block_columns=64, block_rows=64),
        BackwardWidthBand(max_block_columns=128, block_rows=32),
        BackwardWidthBand(max_block_columns=None, block_rows=16),
    ),
    backward_min_programs=128,
)
_PROFILE = LaunchProfileDelta[LayerNormProblem, LayerNormLaunchPolicy](rules=(_PackedAffineBackwardRule(_POLICY),))
BACKWARD_TARGETS = (TargetProfile(TargetSelector(backend="cuda", architectures=("sm90",)), _PROFILE),)
