# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import TargetProfile, TargetSelector

from .generic import INDEXED_REDUCTION_SCHEDULE

INDEXED_REDUCTION_TARGETS = (
    TargetProfile(TargetSelector(backend="cuda", architectures=("sm89",)), INDEXED_REDUCTION_SCHEDULE),
)
