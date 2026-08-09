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
    NormProjectionProblem,
    ParameterBackwardConfig,
    RowConfig,
)

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))

FORWARD_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[NormProjectionProblem, RowConfig](
            default=RowConfig(block_rows=32, num_warps=2, num_stages=3),
        ),
    ),
)

INPUT_BACKWARD_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[NormProjectionProblem, RowConfig](
            default=RowConfig(block_rows=16, num_warps=2, num_stages=3, block_pair_channels=256),
        ),
    ),
)

PARAMETER_BACKWARD_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[NormProjectionProblem, ParameterBackwardConfig](
            default=ParameterBackwardConfig(block_rows=64, block_channels=64, num_warps=4, num_stages=3),
        ),
    ),
)
