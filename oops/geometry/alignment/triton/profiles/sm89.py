# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import replace

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import (
    AffineGapAlignmentConfig,
    AffineGapAlignmentDeltas,
    AffineGapAlignmentProblem,
    AffineGapAlignmentRule,
)
from .generic import PORTABLE_CONFIG

# Ada SM89 (128 SMs, 68 regs/thread in _fill_routes): 4 co-resident warps/SM fill the
# anti-diagonal wavefront across multi-batch inputs while bounding per-batch spin depth to 32;
# tiny batches (<=2) expand up to 128 workers/batch so long alignments span all SMs.
_SM89_DEFAULT = replace(PORTABLE_CONFIG, pipeline_programs_per_multiprocessor=4, max_programs_per_batch=32)
_SM89_DELTA: LaunchProfileDelta[AffineGapAlignmentProblem, AffineGapAlignmentConfig] = LaunchProfileDelta(
    default=_SM89_DEFAULT,
    rules=(
        AffineGapAlignmentRule(
            config=replace(_SM89_DEFAULT, max_programs_per_batch=128),
            max_batches=2,
        ),
    ),
)

SM89_TARGETS: AffineGapAlignmentDeltas = (
    TargetProfile(TargetSelector(backend="cuda", architectures=("sm89",)), _SM89_DELTA),
)
