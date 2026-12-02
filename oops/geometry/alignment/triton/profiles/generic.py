# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import LaunchProfile

from ..schedule import AffineGapAlignmentConfig, AffineGapAlignmentProblem

PORTABLE_CONFIG = AffineGapAlignmentConfig(
    block_rows=32,
    block_columns=32,
    pipeline_programs_per_multiprocessor=2,
    max_programs_per_batch=64,
    workspace_bytes=64 * 1024**2,
    fill_num_warps=1,
    trace_num_warps=1,
)

AFFINE_GAP_ALIGNMENT_PROFILE: LaunchProfile[AffineGapAlignmentProblem, AffineGapAlignmentConfig] = LaunchProfile(
    default=PORTABLE_CONFIG,
)
