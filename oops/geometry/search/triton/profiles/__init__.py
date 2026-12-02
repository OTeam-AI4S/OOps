# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import TargetDescriptor

from ..schedule import SearchSchedule
from .generic import SEARCH_PROFILE
from .sm80 import SM80_TARGETS
from .sm89 import SM89_TARGETS
from .sm90 import SM90_TARGETS

SEARCH_TARGETS = (*SM89_TARGETS, *SM80_TARGETS, *SM90_TARGETS)
SEARCH_SCHEDULE = SearchSchedule(
    profile=SEARCH_PROFILE,
    target_deltas=SEARCH_TARGETS,
)

__all__ = [
    "SEARCH_PROFILE",
    "SEARCH_SCHEDULE",
    "SEARCH_TARGETS",
    "resolve_schedule",
]


def resolve_schedule(target: TargetDescriptor | None) -> SearchSchedule:
    del target
    return SEARCH_SCHEDULE
