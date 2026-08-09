# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from ..schedule import WindowGatherSchedule
from . import sm80, sm89, sm90
from .generic import WINDOW_GATHER_PROFILE

WINDOW_GATHER_SCHEDULE = WindowGatherSchedule(
    generic=WINDOW_GATHER_PROFILE,
    target_deltas=(
        *sm80.WINDOW_GATHER_TARGETS,
        *sm89.WINDOW_GATHER_TARGETS,
        *sm90.WINDOW_GATHER_TARGETS,
    ),
)

__all__ = ["WINDOW_GATHER_SCHEDULE"]
