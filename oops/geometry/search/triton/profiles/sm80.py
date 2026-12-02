# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import replace

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import SearchConfig, SearchDeltas, SearchProblem, SearchRule
from .generic import PORTABLE_CONFIG

_SM80 = TargetSelector(backend="cuda", architectures=("sm80",))
_GDT_CONFIG = replace(PORTABLE_CONFIG, block_positions=256, num_warps=2)

# Keep each independent TM fragment within a warp. GDT has fewer paths
# and uses more lanes per fit once the short-row rules no longer apply.
_SM80_DELTA: LaunchProfileDelta[SearchProblem, SearchConfig] = LaunchProfileDelta(
    rules=(
        SearchRule(
            config=replace(_GDT_CONFIG, num_warps=4), min_size=256, max_total_paths=256, single_mask_buffer=True
        ),
        SearchRule(config=_GDT_CONFIG, min_size=129, single_mask_buffer=True),
    ),
)

SM80_TARGETS: SearchDeltas = (TargetProfile(_SM80, _SM80_DELTA),)
