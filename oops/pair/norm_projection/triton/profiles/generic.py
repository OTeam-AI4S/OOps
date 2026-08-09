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

from ..schedule import (
    NormProjectionProblem,
    NormProjectionRule,
    ParameterBackwardConfig,
    ParameterReductionConfig,
    RowConfig,
)

ROW_FALLBACK = LaunchProfile[NormProjectionProblem, RowConfig](
    RowConfig(
        block_rows=16,
        num_warps=1,
        num_stages=1,
    ),
    rules=(
        NormProjectionRule(RowConfig(16, 8, 1), min_pair_channels=513),
        NormProjectionRule(RowConfig(16, 4, 1), min_pair_channels=257),
    ),
)

PARAMETER_REDUCTION_FALLBACK = LaunchProfile[NormProjectionProblem, ParameterReductionConfig](
    ParameterReductionConfig(block_columns=16, block_splits=32, num_warps=4, num_stages=1)
)

PARAMETER_BACKWARD_FALLBACK = LaunchProfile[NormProjectionProblem, ParameterBackwardConfig](
    ParameterBackwardConfig(
        block_rows=64,
        block_channels=32,
        num_warps=1,
        num_stages=1,
    )
)
