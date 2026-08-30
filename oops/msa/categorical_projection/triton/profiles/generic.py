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

from ..schedule import CategoricalProjectionConfig, CategoricalProjectionProblem, CategoricalProjectionSchedule

SCHEDULE = CategoricalProjectionSchedule(CategoricalProjectionConfig())
BACKWARD_CONTINUOUS_SCHEDULE = CategoricalProjectionSchedule(
    CategoricalProjectionConfig(block_rows=128, block_channels=64, num_warps=4),
    min_dot_block=True,
)
BACKWARD_WEIGHT_SCHEDULE = CategoricalProjectionSchedule(
    CategoricalProjectionConfig(block_rows=64, block_channels=64, num_warps=4, max_splits=64),
    min_dot_block=True,
    split_rows=True,
)

FALLBACK = LaunchProfile[CategoricalProjectionProblem, CategoricalProjectionSchedule](SCHEDULE)
BACKWARD_CONTINUOUS_FALLBACK = LaunchProfile[CategoricalProjectionProblem, CategoricalProjectionSchedule](
    BACKWARD_CONTINUOUS_SCHEDULE
)
BACKWARD_WEIGHT_FALLBACK = LaunchProfile[CategoricalProjectionProblem, CategoricalProjectionSchedule](
    BACKWARD_WEIGHT_SCHEDULE
)
