# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import replace

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import SearchConfig, SearchDeltas, SearchProblem, SearchRule
from .generic import PORTABLE_CONFIG

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))

# TM exposes enough independent paths to keep each quaternion fit within
# a warp. GDT has fewer paths and benefits from wider coordinate reductions.
_SM90_DELTA: LaunchProfileDelta[SearchProblem, SearchConfig] = LaunchProfileDelta(
    rules=(
        SearchRule(
            config=replace(PORTABLE_CONFIG, block_positions=512, num_warps=8),
            min_size=1024,
            max_total_paths=132,
            single_mask_buffer=True,
        ),
        SearchRule(
            config=replace(PORTABLE_CONFIG, block_positions=512, num_warps=4),
            min_size=257,
            max_total_paths=264,
            single_mask_buffer=True,
        ),
        SearchRule(
            config=replace(PORTABLE_CONFIG, block_positions=256, num_warps=4),
            min_size=129,
            max_total_paths=264,
            single_mask_buffer=True,
        ),
        SearchRule(config=replace(PORTABLE_CONFIG, num_warps=2), min_size=129, single_mask_buffer=True),
    ),
)

SM90_TARGETS: SearchDeltas = (TargetProfile(_SM90, _SM90_DELTA),)
