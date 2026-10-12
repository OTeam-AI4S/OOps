# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import (
    WeightedMeanBackwardConfig,
    WeightedMeanBackwardProblem,
    WeightedMeanBackwardRule,
    WeightedMeanForwardConfig,
    WeightedMeanForwardProblem,
    WeightedMeanForwardRule,
)

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))

FORWARD_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[WeightedMeanForwardProblem, WeightedMeanForwardConfig](
            rules=(
                WeightedMeanForwardRule(
                    config=WeightedMeanForwardConfig(max_block_observations=1024, num_warps=2),
                    min_observations=1024,
                    allow_double=False,
                ),
            ),
        ),
    ),
)

BACKWARD_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[WeightedMeanBackwardProblem, WeightedMeanBackwardConfig](
            rules=(
                WeightedMeanBackwardRule(
                    config=WeightedMeanBackwardConfig(
                        max_block_output=64,
                        max_block_repeats=16,
                        tile_budget=1024,
                        num_warps=8,
                        reduction_programs=4096,
                    ),
                    min_elements=64,
                    min_repeats=16,
                    require_fused_pair=True,
                    allow_double=False,
                ),
                WeightedMeanBackwardRule(
                    config=WeightedMeanBackwardConfig(
                        max_block_output=512, max_block_repeats=1, tile_budget=512, num_warps=4
                    ),
                    require_unbroadcast=True,
                ),
            ),
        ),
    ),
)
