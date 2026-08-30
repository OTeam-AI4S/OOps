# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from ..schedule import MaskedKnnSchedule
from . import sm80, sm89, sm90
from .generic import (
    MASKED_KNN_BACKWARD_ATOMIC_FALLBACK,
    MASKED_KNN_BACKWARD_DETERMINISTIC_FALLBACK,
    MASKED_KNN_FALLBACK,
)

MASKED_KNN = MaskedKnnSchedule(
    forward=MASKED_KNN_FALLBACK,
    forward_deltas=(*sm80.MASKED_KNN_TARGETS, *sm89.MASKED_KNN_TARGETS, *sm90.MASKED_KNN_TARGETS),
    backward_atomic=MASKED_KNN_BACKWARD_ATOMIC_FALLBACK,
    backward_atomic_deltas=(
        *sm80.MASKED_KNN_BACKWARD_ATOMIC_TARGETS,
        *sm89.MASKED_KNN_BACKWARD_ATOMIC_TARGETS,
    ),
    backward_deterministic=MASKED_KNN_BACKWARD_DETERMINISTIC_FALLBACK,
    backward_deterministic_deltas=(*sm89.MASKED_KNN_BACKWARD_DETERMINISTIC_TARGETS,),
)

__all__ = ["MASKED_KNN"]
