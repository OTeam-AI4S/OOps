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

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import (
    WeightedMeanBackwardConfig,
    WeightedMeanBackwardProblem,
    WeightedMeanBackwardRule,
    WeightedMeanForwardConfig,
    WeightedMeanForwardProblem,
    WeightedMeanForwardRule,
)

_SM89 = TargetSelector(backend="cuda", architectures=("sm89",))

FORWARD_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[WeightedMeanForwardProblem, WeightedMeanForwardConfig](
            default=WeightedMeanForwardConfig(max_block_observations=1024, num_warps=4),
            rules=(
                WeightedMeanForwardRule(
                    config=WeightedMeanForwardConfig(max_block_observations=2048, num_warps=8),
                    min_observations=1024,
                    allow_double=False,
                ),
            ),
        ),
    ),
)

BACKWARD_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[WeightedMeanBackwardProblem, WeightedMeanBackwardConfig](
            rules=(
                WeightedMeanBackwardRule(
                    config=WeightedMeanBackwardConfig(
                        max_block_output=512, max_block_repeats=1, tile_budget=512, num_warps=4
                    ),
                    require_unbroadcast=True,
                ),
            ),
        ),
    ),
)
