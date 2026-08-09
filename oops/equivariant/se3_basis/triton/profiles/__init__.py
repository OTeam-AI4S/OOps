# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import TargetDescriptor, select_target_profile

from ..schedule import SE3BasisSchedule
from .generic import SE3_BASIS_SCHEDULE
from .sm89 import SE3_BASIS_TARGETS

__all__ = ["resolve_schedule"]


def resolve_schedule(target: TargetDescriptor | None) -> SE3BasisSchedule:
    return select_target_profile(SE3_BASIS_SCHEDULE, target=target, profiles=SE3_BASIS_TARGETS)
