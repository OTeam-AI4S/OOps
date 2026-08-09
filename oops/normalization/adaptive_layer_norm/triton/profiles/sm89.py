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
    AdaptiveLayerNormBackwardRule,
    AdaptiveLayerNormForwardRule,
    AdaptiveLayerNormProblem,
    ProjectionConfig,
)

_SM89 = TargetSelector(backend="cuda", architectures=("sm89",))

FORWARD_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[AdaptiveLayerNormProblem, ProjectionConfig](
            rules=(
                AdaptiveLayerNormForwardRule(
                    ProjectionConfig(32, 64, 64, 4, 2),
                    min_tiles_per_sm=1,
                    min_conditioning_size=64,
                    dtypes=(torch.float16, torch.bfloat16, torch.float32),
                ),
            )
        ),
    ),
)

BACKWARD_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[AdaptiveLayerNormProblem, AdaptiveLayerNormBackwardConfig](
            rules=(
                AdaptiveLayerNormBackwardRule(
                    AdaptiveLayerNormBackwardConfig(
                        tile_elements=2048,
                        max_block_rows=32,
                        max_partial_blocks=1024,
                        num_warps=4,
                        projection_tile=32,
                        projection_num_warps=4,
                        parameter_block=256,
                        parameter_num_warps=4,
                    ),
                    min_hidden_size=128,
                ),
            )
        ),
    ),
)
