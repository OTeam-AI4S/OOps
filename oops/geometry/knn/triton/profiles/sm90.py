# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import TargetProfile, TargetSelector

from .generic import SINGLE_WARP_SELECTION

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))

MASKED_KNN_TARGETS = (TargetProfile(_SM90, SINGLE_WARP_SELECTION),)
