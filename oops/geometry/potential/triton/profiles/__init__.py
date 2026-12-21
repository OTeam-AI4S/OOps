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

from oops.core import TargetDescriptor

from ..chain_center_separation_schedule import ChainCenterSeparationSchedule
from ..schedule import LinearFlatBottomSchedule
from . import sm80, sm89, sm90
from .generic import CHAIN_CENTER_SEPARATION_GENERIC_PROFILE, LINEAR_FLAT_BOTTOM_GENERIC_PROFILE

LINEAR_FLAT_BOTTOM_TARGETS = (
    *sm80.LINEAR_FLAT_BOTTOM_SM80_TARGETS,
    *sm89.LINEAR_FLAT_BOTTOM_SM89_TARGETS,
    *sm90.LINEAR_FLAT_BOTTOM_SM90_TARGETS,
)

CHAIN_CENTER_SEPARATION_TARGETS = (
    *sm80.CHAIN_CENTER_SEPARATION_SM80_TARGETS,
    *sm89.CHAIN_CENTER_SEPARATION_SM89_TARGETS,
    *sm90.CHAIN_CENTER_SEPARATION_SM90_TARGETS,
)

LINEAR_FLAT_BOTTOM_SCHEDULE = LinearFlatBottomSchedule(
    generic=LINEAR_FLAT_BOTTOM_GENERIC_PROFILE,
    target_deltas=LINEAR_FLAT_BOTTOM_TARGETS,
)

CHAIN_CENTER_SEPARATION_SCHEDULE = ChainCenterSeparationSchedule(
    generic=CHAIN_CENTER_SEPARATION_GENERIC_PROFILE,
    target_deltas=CHAIN_CENTER_SEPARATION_TARGETS,
)

__all__ = [
    "CHAIN_CENTER_SEPARATION_SCHEDULE",
    "LINEAR_FLAT_BOTTOM_SCHEDULE",
    "resolve_chain_center_separation_schedule",
    "resolve_linear_flat_bottom_schedule",
]


def resolve_linear_flat_bottom_schedule(target: TargetDescriptor | None) -> LinearFlatBottomSchedule:
    del target
    return LINEAR_FLAT_BOTTOM_SCHEDULE


def resolve_chain_center_separation_schedule(target: TargetDescriptor | None) -> ChainCenterSeparationSchedule:
    del target
    return CHAIN_CENTER_SEPARATION_SCHEDULE
