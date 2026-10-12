# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from ..schedule import WeightedMeanBackwardSchedule, WeightedMeanForwardSchedule
from . import sm80, sm89, sm90
from .generic import BACKWARD_PROFILE, FORWARD_PROFILE

WEIGHTED_MEAN_FORWARD_SCHEDULE = WeightedMeanForwardSchedule(
    generic=FORWARD_PROFILE,
    target_deltas=(
        *sm80.FORWARD_TARGETS,
        *sm89.FORWARD_TARGETS,
        *sm90.FORWARD_TARGETS,
    ),
)

WEIGHTED_MEAN_BACKWARD_SCHEDULE = WeightedMeanBackwardSchedule(
    generic=BACKWARD_PROFILE,
    target_deltas=(
        *sm80.BACKWARD_TARGETS,
        *sm89.BACKWARD_TARGETS,
        *sm90.BACKWARD_TARGETS,
    ),
)

__all__ = ["WEIGHTED_MEAN_BACKWARD_SCHEDULE", "WEIGHTED_MEAN_FORWARD_SCHEDULE"]
