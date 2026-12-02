# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import replace

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import InterResidueLddtConfig, InterResidueLddtDeltas, InterResidueLddtProblem
from .generic import PORTABLE_CONFIG

_SM89_DELTA: LaunchProfileDelta[InterResidueLddtProblem, InterResidueLddtConfig] = LaunchProfileDelta(
    default=replace(PORTABLE_CONFIG, count_num_warps=4),
)

SM89_TARGETS: InterResidueLddtDeltas = (
    TargetProfile(TargetSelector(backend="cuda", architectures=("sm89",)), _SM89_DELTA),
)
