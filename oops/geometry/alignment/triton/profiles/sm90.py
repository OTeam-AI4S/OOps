# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import replace

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import AffineGapAlignmentConfig, AffineGapAlignmentDeltas, AffineGapAlignmentProblem
from .generic import PORTABLE_CONFIG

# Budget four concurrent strips per SM to overlap work across independent alignments.
_SM90_CONFIG = replace(PORTABLE_CONFIG, pipeline_programs_per_multiprocessor=4)
_SM90_DELTA: LaunchProfileDelta[AffineGapAlignmentProblem, AffineGapAlignmentConfig] = LaunchProfileDelta(
    default=_SM90_CONFIG,
)

SM90_TARGETS: AffineGapAlignmentDeltas = (
    TargetProfile(TargetSelector(backend="cuda", architectures=("sm90",)), _SM90_DELTA),
)
