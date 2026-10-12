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

_SM80 = TargetSelector(backend="cuda", architectures=("sm80",))

FORWARD_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[WeightedMeanForwardProblem, WeightedMeanForwardConfig](
            rules=(
                WeightedMeanForwardRule(
                    config=WeightedMeanForwardConfig(max_block_observations=1024, num_warps=1),
                    min_observations=33,
                    max_observations=2048,
                    allow_double=False,
                ),
                WeightedMeanForwardRule(
                    config=WeightedMeanForwardConfig(max_block_observations=512, num_warps=2),
                    max_observations=256,
                ),
                WeightedMeanForwardRule(
                    config=WeightedMeanForwardConfig(max_block_observations=1024, num_warps=4),
                    min_observations=257,
                ),
            ),
        ),
    ),
)

BACKWARD_TARGETS = (
    TargetProfile(
        _SM80,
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
            ),
        ),
    ),
)
