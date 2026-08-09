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

import torch

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import (
    FactorizedLinearConfig,
    FactorizedLinearProblem,
    FactorizedLinearRule,
    SegmentedFactorizedLinearConfig,
    SegmentedFactorizedLinearProblem,
    SegmentedFactorizedLinearRule,
)
from .generic import SEGMENTED_PAIR_PROJECTION_FALLBACK, SEGMENTED_TOKEN_REDUCTION_FALLBACK

_SM80 = TargetSelector(backend="cuda", architectures=("sm80",))

PAIR_PROJECTION_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[FactorizedLinearProblem, FactorizedLinearConfig](
            rules=(
                FactorizedLinearRule(
                    FactorizedLinearConfig(32, 64, 32, 4, 3),
                    min_rows=65536,
                    min_channels=128,
                    max_channels=128,
                    dtypes=(torch.float32,),
                    min_pair_channels=128,
                    max_pair_channels=128,
                ),
                FactorizedLinearRule(
                    FactorizedLinearConfig(32, 32, 32, 4, 2),
                    dtypes=(torch.bfloat16,),
                    unaligned_output_row_bytes=32,
                ),
            ),
        ),
    ),
)
SEGMENTED_PAIR_PROJECTION_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[SegmentedFactorizedLinearProblem, SegmentedFactorizedLinearConfig](
            rules=(
                SegmentedFactorizedLinearRule(
                    replace(SEGMENTED_PAIR_PROJECTION_FALLBACK.default, block_rows=128),
                    dtypes=(torch.bfloat16,),
                    min_channels=128,
                    max_channels=128,
                    min_pair_rows=262144,
                ),
            ),
        ),
    ),
)

_BF16_TOKEN_REDUCTION = replace(SEGMENTED_TOKEN_REDUCTION_FALLBACK.default, block_reduction=128)
SEGMENTED_TOKEN_REDUCTION_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[SegmentedFactorizedLinearProblem, SegmentedFactorizedLinearConfig](
            rules=(
                SegmentedFactorizedLinearRule(
                    _BF16_TOKEN_REDUCTION,
                    dtypes=(torch.bfloat16,),
                ),
            ),
        ),
    ),
)
