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

from oops.core import LaunchProfile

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

FAST_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

PORTABLE_LINEAR_FLAT_BOTTOM_CONFIG = LinearFlatBottomConfig(
    block_elements=256,
    num_warps=4,
    persistent_waves=4,
)

LINEAR_FLAT_BOTTOM_GENERIC_PROFILE: LaunchProfile[LinearFlatBottomProblem, LinearFlatBottomConfig] = LaunchProfile(
    default=PORTABLE_LINEAR_FLAT_BOTTOM_CONFIG,
    rules=(
        LinearFlatBottomRule(
            config=LinearFlatBottomConfig(
                block_elements=1024,
                num_warps=8,
                persistent_waves=8,
            ),
            min_elements=1 << 18,
            dtypes=FAST_FLOAT_DTYPES,
        ),
    ),
)

PORTABLE_CHAIN_CENTER_SEPARATION_CONFIG = ChainCenterSeparationConfig(
    block_atoms=256,
    block_scatter=256,
    max_block_pairs=512,
    atom_warps=4,
    scatter_warps=4,
    persistent_waves=6,
)

CHAIN_CENTER_SEPARATION_GENERIC_PROFILE: LaunchProfile[ChainCenterSeparationProblem, ChainCenterSeparationConfig] = (
    LaunchProfile(
        default=PORTABLE_CHAIN_CENTER_SEPARATION_CONFIG,
        rules=(
            ChainCenterSeparationRule(
                config=ChainCenterSeparationConfig(
                    block_atoms=256,
                    block_scatter=512,
                    max_block_pairs=512,
                    atom_warps=4,
                    scatter_warps=8,
                    persistent_waves=6,
                ),
                min_batch_atoms=1 << 16,
                dtypes=FAST_FLOAT_DTYPES,
            ),
        ),
    )
)
