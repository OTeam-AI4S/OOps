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
from .generic import SEGMENTED_PAIR_PROJECTION_FALLBACK

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))

PAIR_PROJECTION_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[FactorizedLinearProblem, FactorizedLinearConfig](
            rules=(
                FactorizedLinearRule(
                    FactorizedLinearConfig(128, 64, 32, 4, 3),
                    min_rows=65536,
                    dtypes=(torch.float16, torch.bfloat16),
                ),
            ),
        ),
    ),
)

SEGMENTED_PAIR_PROJECTION_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[SegmentedFactorizedLinearProblem, SegmentedFactorizedLinearConfig](
            rules=(
                SegmentedFactorizedLinearRule(
                    replace(SEGMENTED_PAIR_PROJECTION_FALLBACK.default, block_rows=128),
                    dtypes=(torch.float16, torch.bfloat16),
                    min_pair_rows=65536,
                ),
            ),
        ),
    ),
)
