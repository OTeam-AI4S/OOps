# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import TargetDescriptor, select_target_profile

from ..indexed_distance_schedule import IndexedDistanceSchedule
from . import sm80, sm89, sm90
from .generic import INDEXED_DISTANCE_SCHEDULE

INDEXED_DISTANCE_TARGETS = (
    *sm89.INDEXED_DISTANCE_TARGETS,
    *sm90.INDEXED_DISTANCE_TARGETS,
    *sm80.INDEXED_DISTANCE_TARGETS,
)

__all__ = [
    "INDEXED_DISTANCE_SCHEDULE",
    "INDEXED_DISTANCE_TARGETS",
    "resolve_schedule",
]


def resolve_schedule(target: TargetDescriptor | None) -> IndexedDistanceSchedule:
    return select_target_profile(INDEXED_DISTANCE_SCHEDULE, target=target, profiles=INDEXED_DISTANCE_TARGETS)
