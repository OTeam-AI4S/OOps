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

from dataclasses import replace

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import PORTABLE_POLICY, BackwardRowTiles, LayerNormLaunchPolicy, LayerNormProblem

_SM89 = TargetSelector(backend="cuda", architectures=("sm89",))

_FORWARD_POLICY = replace(
    PORTABLE_POLICY,
    forward_min_programs=256,
    forward_max_num_warps=8,
)
_BACKWARD_POLICY = replace(
    PORTABLE_POLICY,
    backward_min_programs=256,
    backward_max_num_warps=8,
    backward_max_affine_blocks=1024,
    backward_reduce_block_rows=64,
    backward_reduce_block_columns=16,
    backward_reduce_num_warps=4,
)

FORWARD_TARGETS = (
    TargetProfile(_SM89, LaunchProfileDelta[LayerNormProblem, LayerNormLaunchPolicy](default=_FORWARD_POLICY)),
)
BACKWARD_TARGETS = (
    TargetProfile(_SM89, LaunchProfileDelta[LayerNormProblem, LayerNormLaunchPolicy](default=_BACKWARD_POLICY)),
)

BACKWARD_ROW_TILE_TARGETS: tuple[TargetProfile[BackwardRowTiles | None], ...] = (
    TargetProfile(_SM89, BackwardRowTiles(8192, 32768, 1024, 8)),
)
