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

from ..schedule import WindowGatherConfig, WindowGatherProblem, WindowGatherRule

PORTABLE_DEFAULT = WindowGatherConfig(max_block_channels=128, element_budget=4096, csr_block_points=32, csr_num_warps=4)
DOUBLE_CONFIG = WindowGatherConfig(max_block_channels=64, element_budget=2048, csr_block_points=16, csr_num_warps=4)

WINDOW_GATHER_PROFILE = LaunchProfile[WindowGatherProblem, WindowGatherConfig](
    default=PORTABLE_DEFAULT,
    rules=(
        WindowGatherRule(
            config=DOUBLE_CONFIG,
            dtypes=(torch.float64,),
        ),
        WindowGatherRule(
            config=WindowGatherConfig(
                max_block_channels=128, element_budget=2048, csr_block_points=32, csr_num_warps=4
            ),
            backward_only=True,
        ),
    ),
)
