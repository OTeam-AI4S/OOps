# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import TargetDescriptor, select_target_profile

from ..schedule import IndexedReductionSchedule
from . import sm80, sm89, sm90
from .generic import INDEXED_REDUCTION_SCHEDULE

INDEXED_REDUCTION_TARGETS = (
    *sm80.INDEXED_REDUCTION_TARGETS,
    *sm89.INDEXED_REDUCTION_TARGETS,
    *sm90.INDEXED_REDUCTION_TARGETS,
)

__all__ = ["INDEXED_REDUCTION_SCHEDULE", "resolve_schedule"]


def resolve_schedule(target: TargetDescriptor | None) -> IndexedReductionSchedule:
    return select_target_profile(INDEXED_REDUCTION_SCHEDULE, target=target, profiles=INDEXED_REDUCTION_TARGETS)
