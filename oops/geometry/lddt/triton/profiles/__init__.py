# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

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
