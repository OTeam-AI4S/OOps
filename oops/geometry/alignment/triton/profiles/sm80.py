# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import replace

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import AffineGapAlignmentConfig, AffineGapAlignmentDeltas, AffineGapAlignmentProblem
from .generic import PORTABLE_CONFIG

_SM80_CONFIG = replace(PORTABLE_CONFIG, pipeline_programs_per_multiprocessor=4)
_SM80_DELTA: LaunchProfileDelta[AffineGapAlignmentProblem, AffineGapAlignmentConfig] = LaunchProfileDelta(
    default=_SM80_CONFIG,
)

SM80_TARGETS: AffineGapAlignmentDeltas = (
    TargetProfile(TargetSelector(backend="cuda", architectures=("sm80",)), _SM80_DELTA),
)
