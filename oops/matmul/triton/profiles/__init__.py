# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import TargetProfile, apply_launch_delta

from ..schedule import GroupedMMSchedule
from . import generic as _generic
from . import sm80 as _sm80
from . import sm89 as _sm89
from . import sm90 as _sm90

SCHEDULE = GroupedMMSchedule(
    _generic.SCHEDULE.generic,
    tuple(
        TargetProfile(profile.selector, apply_launch_delta(_generic.SCHEDULE.generic, profile.value))
        for profile in (*_sm80.TARGETS, *_sm89.TARGETS, *_sm90.TARGETS)
    ),
)

__all__ = ["SCHEDULE"]
