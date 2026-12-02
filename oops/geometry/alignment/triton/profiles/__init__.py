# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import TargetDescriptor

from ..schedule import AffineGapAlignmentSchedule
from .generic import AFFINE_GAP_ALIGNMENT_PROFILE
from .sm80 import SM80_TARGETS
from .sm89 import SM89_TARGETS
from .sm90 import SM90_TARGETS

AFFINE_GAP_ALIGNMENT_TARGETS = (*SM80_TARGETS, *SM89_TARGETS, *SM90_TARGETS)
AFFINE_GAP_ALIGNMENT_SCHEDULE = AffineGapAlignmentSchedule(
    profile=AFFINE_GAP_ALIGNMENT_PROFILE,
    target_deltas=AFFINE_GAP_ALIGNMENT_TARGETS,
)

__all__ = [
    "AFFINE_GAP_ALIGNMENT_PROFILE",
    "AFFINE_GAP_ALIGNMENT_SCHEDULE",
    "AFFINE_GAP_ALIGNMENT_TARGETS",
    "resolve_schedule",
]


def resolve_schedule(target: TargetDescriptor | None) -> AffineGapAlignmentSchedule:
    del target
    return AFFINE_GAP_ALIGNMENT_SCHEDULE
