# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import TargetProfile, TargetSelector

from .generic import MULTI_ROW_TILES

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))

DENSE_FORWARD_TARGETS = (TargetProfile(_SM90, MULTI_ROW_TILES),)
DENSE_BACKWARD_TARGETS = (TargetProfile(_SM90, MULTI_ROW_TILES),)
RAGGED_TARGETS = (TargetProfile(_SM90, MULTI_ROW_TILES),)
