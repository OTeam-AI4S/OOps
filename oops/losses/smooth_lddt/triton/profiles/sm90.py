# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import SmoothLddtDenseConfig, SmoothLddtDenseProblem, SmoothLddtDenseRule, SmoothLddtDenseSchedule

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))
DENSE_FORWARD_SM90 = SmoothLddtDenseSchedule(SmoothLddtDenseConfig(block_pairs=512))

DENSE_FORWARD_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[SmoothLddtDenseProblem, SmoothLddtDenseSchedule](
            rules=(SmoothLddtDenseRule(DENSE_FORWARD_SM90, fill_wave=True),)
        ),
    ),
)
