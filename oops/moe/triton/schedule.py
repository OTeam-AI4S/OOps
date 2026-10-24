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

from dataclasses import dataclass

from oops.core import CoreLaunchContext, select_core_tile
from oops.core._math import _ceil_div, _next_power_of_two

from .profiles import MOE_ROUTING_PROFILE


@dataclass(frozen=True, slots=True)
class RoutingLaunch:
    block_tokens: int
    block_assignments: int
    block_channels: int
    block_routes: int
    num_warps: int
    token_programs: int
    assignment_programs: int


def _routing_launch(tokens: int, channels: int, top_k: int) -> RoutingLaunch:
    tile = select_core_tile(CoreLaunchContext(max(tokens, 1), max(channels, 1)), MOE_ROUTING_PROFILE)
    assert tile.block_channels is not None and tile.block_reduction is not None
    block_routes = min(tile.block_reduction, _next_power_of_two(max(top_k, 1)))
    token_programs = _ceil_div(tokens, tile.block_rows) * _ceil_div(channels, tile.block_channels)
    assignment_programs = _ceil_div(tokens * top_k, tile.block_rows)
    return RoutingLaunch(
        tile.block_rows,
        tile.block_rows,
        tile.block_channels,
        block_routes,
        tile.num_warps,
        token_programs,
        assignment_programs,
    )
