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
    LinearFlatBottomConfig,
    LinearFlatBottomProblem,
    LinearFlatBottomRule,
)
from .generic import FAST_FLOAT_DTYPES

_SM80_SELECTOR = TargetSelector(backend="cuda", architectures=("sm80", "sm86", "sm87"))

LINEAR_FLAT_BOTTOM_SM80_TARGETS = (
    TargetProfile(
        _SM80_SELECTOR,
        LaunchProfileDelta[LinearFlatBottomProblem, LinearFlatBottomConfig](
            default=LinearFlatBottomConfig(
                block_elements=512,
                nd_block_elements=256,
                target_2d_elements=512,
                max_block_columns=256,
                persistent_waves=6,
                num_warps_1d=4,
                num_warps_nd=4,
            ),
            rules=(
                LinearFlatBottomRule(
                    config=LinearFlatBottomConfig(
                        block_elements=1024,
                        nd_block_elements=512,
                        target_2d_elements=1024,
                        max_block_columns=512,
                        persistent_waves=6,
                        num_warps_1d=8,
                        num_warps_nd=4,
                    ),
                    min_elements=1 << 17,
                    dtypes=FAST_FLOAT_DTYPES,
                ),
                LinearFlatBottomRule(
                    config=LinearFlatBottomConfig(
                        block_elements=512,
                        nd_block_elements=256,
                        target_2d_elements=512,
                        max_block_columns=256,
                        persistent_waves=6,
                        num_warps_1d=8,
                        num_warps_nd=4,
                    ),
                    min_elements=1 << 17,
                    dtypes=(torch.float64,),
                ),
            ),
        ),
    ),
)
