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

from oops.core import TargetDescriptor, select_target_profile

from ..schedule import IndexedSignedDihedralSchedule
from . import sm80, sm89, sm90
from .generic import INDEXED_SIGNED_DIHEDRAL_SCHEDULE

INDEXED_SIGNED_DIHEDRAL_TARGETS = (
    *sm89.INDEXED_SIGNED_DIHEDRAL_TARGETS,
    *sm90.INDEXED_SIGNED_DIHEDRAL_TARGETS,
    *sm80.INDEXED_SIGNED_DIHEDRAL_TARGETS,
)

__all__ = [
    "INDEXED_SIGNED_DIHEDRAL_SCHEDULE",
    "INDEXED_SIGNED_DIHEDRAL_TARGETS",
    "resolve_schedule",
]


def resolve_schedule(target: TargetDescriptor | None) -> IndexedSignedDihedralSchedule:
    return select_target_profile(
        INDEXED_SIGNED_DIHEDRAL_SCHEDULE,
        target=target,
        profiles=INDEXED_SIGNED_DIHEDRAL_TARGETS,
    )
