# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import replace

import torch

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import InterResidueLddtConfig, InterResidueLddtDeltas, InterResidueLddtProblem, LddtCountsRule
from .generic import PORTABLE_CONFIG

# Keep the portable two-warp tile for short grids and FP64. Larger FP32
# grids have enough row tiles to keep 32 by 32 atom pairs in one warp.
_WIDE = replace(PORTABLE_CONFIG, block_atoms=32, count_num_warps=1)
_MIN_ROW_TILES = 256
_SM90_DELTA = LaunchProfileDelta[InterResidueLddtProblem, InterResidueLddtConfig](
    rules=(
        LddtCountsRule(
            config=_WIDE,
            dtypes=(torch.float32,),
            min_atoms=(_MIN_ROW_TILES - 1) * _WIDE.block_atoms + 1,
        ),
    )
)

SM90_TARGETS: InterResidueLddtDeltas = (
    TargetProfile(TargetSelector(backend="cuda", architectures=("sm90",)), _SM90_DELTA),
)
