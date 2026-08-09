# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass, replace

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector
from oops.runtime import HALF_DTYPES

from ..schedule import PORTABLE_POLICY, BackwardWidthBand, LayerNormLaunchPolicy, LayerNormProblem


@dataclass(frozen=True, slots=True)
class _HalfBackwardTileRule:
    config: LayerNormLaunchPolicy

    def can_implement(self, problem: LayerNormProblem) -> bool:
        return problem.dtype in HALF_DTYPES and problem.block_columns == 512

    def is_preferred(self, problem: LayerNormProblem) -> bool:
        return self.can_implement(problem)


_POLICY = replace(
    PORTABLE_POLICY,
    backward_warp_columns=256,
    backward_max_num_warps=8,
    backward_reduce_block_rows=128,
    backward_reduce_block_columns=8,
    backward_reduce_num_warps=8,
)
_HALF_TILED = replace(
    _POLICY,
    backward_width_bands=(BackwardWidthBand(max_block_columns=None, block_rows=32),),
    backward_max_num_warps=2,
    backward_tile_elements=2048,
)
_PROFILE: LaunchProfileDelta[LayerNormProblem, LayerNormLaunchPolicy] = LaunchProfileDelta(
    default=_POLICY, rules=(_HalfBackwardTileRule(_HALF_TILED),)
)
BACKWARD_TARGETS = (TargetProfile(TargetSelector(backend="cuda", architectures=("sm80",)), _PROFILE),)
