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

from oops.core import (
    CoreLaunchContext,
    CoreLaunchRule,
    CoreTileConfig,
    LaunchProfileDelta,
    TargetProfile,
    TargetSelector,
)

from .generic import MOE_ROUTING_WIDE

_SM89 = TargetSelector(backend="cuda", architectures=("sm89",))

_SM89_ROUTING_VERY_WIDE = CoreTileConfig(
    name="routing_sm89_512", block_rows=1, block_channels=512, block_reduction=32, num_warps=4
)

ROUTING_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[CoreLaunchContext, CoreTileConfig](
            rules=(
                CoreLaunchRule(_SM89_ROUTING_VERY_WIDE, min_rows=64, min_channels=1024),
                CoreLaunchRule(MOE_ROUTING_WIDE, min_rows=32, min_channels=256),
            ),
        ),
    ),
)
