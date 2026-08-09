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

from oops.core import (
    CoreLaunchContext,
    CoreLaunchRule,
    CoreTileConfig,
    LaunchProfileDelta,
    TargetProfile,
    TargetSelector,
)
from oops.runtime import HALF_DTYPES

from .generic import BACKWARD_PAIR_FALLBACK, DUAL_PROJECTION_FALLBACK

_SM89 = TargetSelector(backend="cuda", architectures=("sm89",))

PACKED_DUAL_PROJECTION_CONFIG = replace(
    DUAL_PROJECTION_FALLBACK.default,
    name="outer_product_mean_packed_dual_projection_sm89",
    block_channels=64,
    num_warps=8,
)

_BACKWARD_PAIR_HALF = replace(
    BACKWARD_PAIR_FALLBACK.default,
    name="outer_product_mean_backward_pair_half_sm89",
    block_rows=32,
    block_channels=128,
)
BACKWARD_PAIR_HALF_TARGET = TargetProfile(
    _SM89,
    LaunchProfileDelta[CoreLaunchContext, CoreTileConfig](
        rules=(CoreLaunchRule(config=_BACKWARD_PAIR_HALF, dtypes=HALF_DTYPES),)
    ),
)

SEGMENTED_WORKSPACE_TARGETS = (TargetProfile(_SM89, 64 << 20),)
