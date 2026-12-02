# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import replace

import torch

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import InterResidueLddtConfig, InterResidueLddtDeltas, InterResidueLddtProblem, LddtCountsRule
from .generic import PORTABLE_CONFIG

_SMALL_TILE = replace(PORTABLE_CONFIG, count_num_warps=1)
_SM80_DELTA: LaunchProfileDelta[InterResidueLddtProblem, InterResidueLddtConfig] = LaunchProfileDelta(
    default=replace(_SMALL_TILE, block_atoms=32),
    rules=(
        LddtCountsRule(config=_SMALL_TILE, dtypes=(torch.float64,)),
        LddtCountsRule(config=_SMALL_TILE, max_atoms=2048),
        # On long structures, grouping adjacent bounds checks amortizes the
        # cost of traversing distant atom blocks.
        LddtCountsRule(config=replace(_SMALL_TILE, group_columns=8), min_atoms=12_288),
    ),
)

SM80_TARGETS: InterResidueLddtDeltas = (
    TargetProfile(TargetSelector(backend="cuda", architectures=("sm80",)), _SM80_DELTA),
)
