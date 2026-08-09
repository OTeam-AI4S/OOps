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

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import (
    AdaptiveLayerNormBackwardConfig,
    AdaptiveLayerNormForwardRule,
    AdaptiveLayerNormProblem,
    ProjectionConfig,
)

_SM80 = TargetSelector(backend="cuda", architectures=("sm80",))

FORWARD_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[AdaptiveLayerNormProblem, ProjectionConfig](
            rules=(
                AdaptiveLayerNormForwardRule(
                    ProjectionConfig(32, 64, 64, 4, 2),
                    min_tiles_per_sm=1,
                    dtypes=(torch.float32,),
                ),
            )
        ),
    ),
)

BACKWARD_TARGETS: tuple[
    TargetProfile[LaunchProfileDelta[AdaptiveLayerNormProblem, AdaptiveLayerNormBackwardConfig]], ...
] = ()
