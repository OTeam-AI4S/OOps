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
from oops.runtime import HALF_DTYPES

from ..schedule import (
    GateLinearProblem,
    GateLinearRule,
    GateProjectionConfig,
    GateProjectionProblem,
    GateProjectionRule,
)

_SM89 = TargetSelector(backend="cuda", architectures=("sm89",))
_SMALL_DEFAULT = GateProjectionConfig(
    block_rows=32, block_gate=32, block_reduction=32, num_warps=4, num_stages=2, prefer_flat_grid=True
)
_HALF_MEDIUM = GateProjectionConfig(64, 64, 64, 4, 2, prefer_flat_grid=True)
_HALF_LARGE = GateProjectionConfig(64, 64, 64, 4, 2, prefer_flat_grid=True)
_FP32_MEDIUM = GateProjectionConfig(64, 64, 32, 4, 2, prefer_flat_grid=True)

PROJECTION_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[GateProjectionProblem, GateProjectionConfig](
            default=_SMALL_DEFAULT,
            rules=(
                GateProjectionRule(_HALF_LARGE, HALF_DTYPES, min_values=1 << 17),
                GateProjectionRule(_HALF_MEDIUM, HALF_DTYPES, min_values=1 << 14),
                GateProjectionRule(_FP32_MEDIUM, (torch.float32,), min_values=1 << 15),
            ),
        ),
    ),
)
LINEAR_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[GateLinearProblem, GateProjectionConfig](
            default=_SMALL_DEFAULT,
            rules=(
                GateLinearRule(_HALF_LARGE, HALF_DTYPES, min_values=1 << 17),
                GateLinearRule(_HALF_MEDIUM, HALF_DTYPES, min_values=1 << 14),
                GateLinearRule(_FP32_MEDIUM, (torch.float32,), min_values=1 << 15),
            ),
        ),
    ),
)
