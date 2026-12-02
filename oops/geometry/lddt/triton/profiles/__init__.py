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

from ..schedule import InterResidueLddtSchedule
from .generic import INTER_RESIDUE_LDDT_PROFILE
from .sm80 import SM80_TARGETS
from .sm89 import SM89_TARGETS
from .sm90 import SM90_TARGETS

INTER_RESIDUE_LDDT_TARGETS = (*SM80_TARGETS, *SM89_TARGETS, *SM90_TARGETS)
INTER_RESIDUE_LDDT_SCHEDULE = InterResidueLddtSchedule(
    profile=INTER_RESIDUE_LDDT_PROFILE,
    target_deltas=INTER_RESIDUE_LDDT_TARGETS,
)

__all__ = [
    "INTER_RESIDUE_LDDT_PROFILE",
    "INTER_RESIDUE_LDDT_SCHEDULE",
    "INTER_RESIDUE_LDDT_TARGETS",
    "resolve_schedule",
]


def resolve_schedule(target: TargetDescriptor | None) -> InterResidueLddtSchedule:
    del target
    return INTER_RESIDUE_LDDT_SCHEDULE
