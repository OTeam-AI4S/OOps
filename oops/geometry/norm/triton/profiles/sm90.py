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

from ..schedule import SmoothedVectorNormConfig, SmoothedVectorNormProblem, SmoothedVectorNormRule

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))

_DENSE_FORWARD = LaunchProfileDelta[SmoothedVectorNormProblem, SmoothedVectorNormConfig](
    rules=(
        SmoothedVectorNormRule(
            SmoothedVectorNormConfig(block_channels=512, block_rows=1, num_warps=8),
            min_width=512,
        ),
    )
)
_DENSE_BACKWARD = LaunchProfileDelta[SmoothedVectorNormProblem, SmoothedVectorNormConfig](
    rules=(
        SmoothedVectorNormRule(
            SmoothedVectorNormConfig(block_channels=512, block_rows=1, num_warps=8),
            min_width=512,
        ),
    )
)
_RAGGED = LaunchProfileDelta[SmoothedVectorNormProblem, SmoothedVectorNormConfig](
    rules=(
        SmoothedVectorNormRule(
            SmoothedVectorNormConfig(block_channels=512, block_rows=1, num_warps=8),
            min_width=512,
        ),
    )
)

DENSE_FORWARD_TARGETS = (TargetProfile(_SM90, _DENSE_FORWARD),)
DENSE_BACKWARD_TARGETS = (TargetProfile(_SM90, _DENSE_BACKWARD),)
RAGGED_TARGETS = (TargetProfile(_SM90, _RAGGED),)
