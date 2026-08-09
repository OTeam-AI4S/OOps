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

from ..schedule import WindowGatherConfig, WindowGatherProblem, WindowGatherRule

WINDOW_GATHER_TARGETS = (
    TargetProfile(
        TargetSelector(backend="cuda", architectures=("sm90",)),
        LaunchProfileDelta[WindowGatherProblem, WindowGatherConfig](
            rules=(
                WindowGatherRule(
                    config=WindowGatherConfig(
                        max_block_channels=64, element_budget=2048, csr_block_points=16, csr_num_warps=4
                    ),
                    dtypes=(torch.float64,),
                ),
            ),
        ),
    ),
)
