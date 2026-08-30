# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from ..schedule import MsaMaskSchedule, PairMaskSchedule
from . import sm80, sm89, sm90
from .generic import MSA_MASK_PROFILE, PAIR_MASK_PROFILE

MSA_MASK_SCHEDULE = MsaMaskSchedule(
    generic=MSA_MASK_PROFILE,
    target_deltas=(
        *sm80.MSA_MASK_TARGETS,
        *sm89.MSA_MASK_TARGETS,
        *sm90.MSA_MASK_TARGETS,
    ),
)

PAIR_MASK_SCHEDULE = PairMaskSchedule(
    generic=PAIR_MASK_PROFILE,
    target_deltas=(
        *sm80.PAIR_MASK_TARGETS,
        *sm89.PAIR_MASK_TARGETS,
        *sm90.PAIR_MASK_TARGETS,
    ),
)

__all__ = ["MSA_MASK_SCHEDULE", "PAIR_MASK_SCHEDULE"]
