# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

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
