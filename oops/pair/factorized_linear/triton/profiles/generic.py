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
    BiasReductionConfig,
    FactorizedLinearConfig,
    FactorizedLinearProblem,
    PartialReductionConfig,
    SegmentedFactorizedLinearConfig,
    SegmentedFactorizedLinearProblem,
    TokenReductionConfig,
)

PAIR_PROJECTION_FALLBACK = LaunchProfile[FactorizedLinearProblem, FactorizedLinearConfig](
    FactorizedLinearConfig(
        block_rows=64,
        block_channels=64,
        block_reduction=32,
        num_warps=4,
        num_stages=3,
    )
)

TOKEN_PROJECTION_FALLBACK = LaunchProfile[FactorizedLinearProblem, FactorizedLinearConfig](
    FactorizedLinearConfig(
        block_rows=64,
        block_channels=64,
        block_reduction=32,
        num_warps=4,
        num_stages=3,
    )
)

TOKEN_REDUCTION_FALLBACK = LaunchProfile[FactorizedLinearProblem, TokenReductionConfig](
    TokenReductionConfig(
        block_channels=64,
        block_reduction=64,
        num_warps=4,
        num_stages=1,
    )
)

BACKWARD_GEMM_FALLBACK = LaunchProfile[FactorizedLinearProblem, FactorizedLinearConfig](
    FactorizedLinearConfig(
        block_rows=64,
        block_channels=64,
        block_reduction=32,
        num_warps=4,
        num_stages=2,
    )
)

WEIGHT_BACKWARD_FALLBACK = LaunchProfile[FactorizedLinearProblem, FactorizedLinearConfig](
    FactorizedLinearConfig(
        block_rows=64,
        block_channels=64,
        block_reduction=32,
        num_warps=4,
        num_stages=2,
    )
)

BIAS_REDUCTION_FALLBACK = LaunchProfile[FactorizedLinearProblem, BiasReductionConfig](
    BiasReductionConfig(
        block_rows=256,
        block_channels=64,
        max_splits=256,
        num_warps=4,
        num_stages=1,
    )
)

PARTIAL_REDUCTION_FALLBACK = LaunchProfile[FactorizedLinearProblem, PartialReductionConfig](
    PartialReductionConfig(
        block_columns=32,
        block_splits=32,
        num_warps=4,
        num_stages=1,
    )
)

_SEGMENTED_DEFAULT = SegmentedFactorizedLinearConfig(
    block_rows=64,
    block_channels=64,
    block_reduction=32,
    num_warps=4,
    num_stages=3,
    programs_per_multiprocessor=2,
)
SEGMENTED_TOKEN_PROJECTION_FALLBACK = LaunchProfile[SegmentedFactorizedLinearProblem, SegmentedFactorizedLinearConfig](
    _SEGMENTED_DEFAULT
)
SEGMENTED_PAIR_PROJECTION_FALLBACK = LaunchProfile[SegmentedFactorizedLinearProblem, SegmentedFactorizedLinearConfig](
    _SEGMENTED_DEFAULT
)
SEGMENTED_TOKEN_REDUCTION_FALLBACK = LaunchProfile[SegmentedFactorizedLinearProblem, SegmentedFactorizedLinearConfig](
    SegmentedFactorizedLinearConfig(
        block_rows=1,
        block_channels=64,
        block_reduction=64,
        num_warps=4,
        num_stages=1,
        programs_per_multiprocessor=2,
    )
)
