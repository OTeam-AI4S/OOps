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

from oops.core import LaunchProfile

from ..schedule import SmoothedVectorNormConfig, SmoothedVectorNormProblem, SmoothedVectorNormRule

_WIDTH_RULES = (
    SmoothedVectorNormRule(SmoothedVectorNormConfig(block_channels=1, block_rows=128, num_warps=4), max_width=1),
    SmoothedVectorNormRule(SmoothedVectorNormConfig(block_channels=2, block_rows=64, num_warps=4), max_width=2),
    SmoothedVectorNormRule(SmoothedVectorNormConfig(block_channels=4, block_rows=32, num_warps=4), max_width=4),
    SmoothedVectorNormRule(SmoothedVectorNormConfig(block_channels=8, block_rows=16, num_warps=4), max_width=8),
    SmoothedVectorNormRule(SmoothedVectorNormConfig(block_channels=16, block_rows=8, num_warps=4), max_width=16),
    SmoothedVectorNormRule(SmoothedVectorNormConfig(block_channels=32, block_rows=4, num_warps=4), max_width=32),
    SmoothedVectorNormRule(SmoothedVectorNormConfig(block_channels=64, block_rows=2, num_warps=4), max_width=64),
    SmoothedVectorNormRule(SmoothedVectorNormConfig(block_channels=128, block_rows=1, num_warps=4), max_width=128),
)

SMOOTHED_VECTOR_NORM_DENSE_FORWARD_FALLBACK = LaunchProfile[SmoothedVectorNormProblem, SmoothedVectorNormConfig](
    default=SmoothedVectorNormConfig(block_channels=256, block_rows=1, num_warps=4),
    rules=_WIDTH_RULES,
)

SMOOTHED_VECTOR_NORM_DENSE_BACKWARD_FALLBACK = LaunchProfile[SmoothedVectorNormProblem, SmoothedVectorNormConfig](
    default=SmoothedVectorNormConfig(block_channels=256, block_rows=1, num_warps=4),
    rules=_WIDTH_RULES,
)

SMOOTHED_VECTOR_NORM_RAGGED_FALLBACK = LaunchProfile[SmoothedVectorNormProblem, SmoothedVectorNormConfig](
    default=SmoothedVectorNormConfig(block_channels=256, block_rows=1, num_warps=4),
    rules=_WIDTH_RULES,
)
