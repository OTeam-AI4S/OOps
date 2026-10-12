# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from ..schedule import SmoothedVectorNormSchedule
from . import sm80, sm89, sm90
from .generic import (
    SMOOTHED_VECTOR_NORM_DENSE_BACKWARD_FALLBACK,
    SMOOTHED_VECTOR_NORM_DENSE_FORWARD_FALLBACK,
    SMOOTHED_VECTOR_NORM_RAGGED_FALLBACK,
)

SMOOTHED_VECTOR_NORM_SCHEDULE = SmoothedVectorNormSchedule(
    dense_forward=SMOOTHED_VECTOR_NORM_DENSE_FORWARD_FALLBACK,
    dense_backward=SMOOTHED_VECTOR_NORM_DENSE_BACKWARD_FALLBACK,
    ragged=SMOOTHED_VECTOR_NORM_RAGGED_FALLBACK,
    dense_forward_deltas=(
        *sm80.DENSE_FORWARD_TARGETS,
        *sm89.DENSE_FORWARD_TARGETS,
        *sm90.DENSE_FORWARD_TARGETS,
    ),
    dense_backward_deltas=(
        *sm80.DENSE_BACKWARD_TARGETS,
        *sm89.DENSE_BACKWARD_TARGETS,
        *sm90.DENSE_BACKWARD_TARGETS,
    ),
    ragged_deltas=(
        *sm80.RAGGED_TARGETS,
        *sm89.RAGGED_TARGETS,
        *sm90.RAGGED_TARGETS,
    ),
)

__all__ = ["SMOOTHED_VECTOR_NORM_SCHEDULE"]
