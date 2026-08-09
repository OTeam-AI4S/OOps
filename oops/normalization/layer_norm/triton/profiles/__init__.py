# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from ..schedule import LayerNormPhaseProfile, LayerNormScheduleCatalog
from . import sm80, sm89, sm90
from .generic import BACKWARD_FALLBACK, FORWARD_FALLBACK

FORWARD_TARGETS = (*sm89.FORWARD_TARGETS,)
BACKWARD_TARGETS = (*sm80.BACKWARD_TARGETS, *sm89.BACKWARD_TARGETS, *sm90.BACKWARD_TARGETS)

SCHEDULES = LayerNormScheduleCatalog(
    forward=LayerNormPhaseProfile(FORWARD_FALLBACK, FORWARD_TARGETS),
    backward=LayerNormPhaseProfile(BACKWARD_FALLBACK, BACKWARD_TARGETS),
)

__all__ = [
    "BACKWARD_FALLBACK",
    "BACKWARD_TARGETS",
    "FORWARD_FALLBACK",
    "FORWARD_TARGETS",
    "SCHEDULES",
]
