# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.feedforward.triton import DenseFFNSchedule

from . import generic as _generic
from . import sm80 as _sm80
from . import sm89 as _sm89
from . import sm90 as _sm90

SCHEDULE = DenseFFNSchedule.from_deltas(
    _generic.PROFILE,
    (*_sm80.TARGETS, *_sm89.TARGETS, *_sm90.TARGETS),
)

__all__ = ["SCHEDULE"]
