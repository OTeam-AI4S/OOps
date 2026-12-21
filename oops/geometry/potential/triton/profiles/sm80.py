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

from ..chain_center_separation_schedule import (
    ChainCenterSeparationConfig,
    ChainCenterSeparationProblem,
    ChainCenterSeparationRule,
)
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
                block_elements=256,
                num_warps=4,
                persistent_waves=8,
            ),
            rules=(
                LinearFlatBottomRule(
                    config=LinearFlatBottomConfig(
                        block_elements=1024,
                        num_warps=8,
                        persistent_waves=16,
                    ),
                    min_elements=1 << 17,
                    backward=False,
                    dtypes=FAST_FLOAT_DTYPES,
                ),
                LinearFlatBottomRule(
                    config=LinearFlatBottomConfig(
                        block_elements=1024,
                        num_warps=8,
                        persistent_waves=16,
                    ),
                    min_elements=1 << 17,
                    max_rank=1,
                    backward=True,
                    dtypes=FAST_FLOAT_DTYPES,
                ),
                LinearFlatBottomRule(
                    config=LinearFlatBottomConfig(
                        block_elements=256,
                        num_warps=4,
                        persistent_waves=8,
                    ),
                    min_elements=1 << 17,
                    backward=True,
                    dtypes=FAST_FLOAT_DTYPES,
                ),
                LinearFlatBottomRule(
                    config=LinearFlatBottomConfig(
                        block_elements=512,
                        num_warps=8,
                        persistent_waves=8,
                    ),
                    min_elements=1 << 17,
                    dtypes=(torch.float64,),
                ),
            ),
        ),
    ),
)

CHAIN_CENTER_SEPARATION_SM80_TARGETS = (
    TargetProfile(
        _SM80_SELECTOR,
        LaunchProfileDelta[ChainCenterSeparationProblem, ChainCenterSeparationConfig](
            rules=(
                ChainCenterSeparationRule(
                    config=ChainCenterSeparationConfig(
                        block_atoms=256,
                        block_scatter=512,
                        max_block_pairs=512,
                        atom_warps=4,
                        scatter_warps=8,
                        persistent_waves=8,
                    ),
                    min_batch_atoms=1 << 16,
                    dtypes=FAST_FLOAT_DTYPES,
                ),
            ),
        ),
    ),
)
