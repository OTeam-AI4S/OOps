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

_SM89 = TargetSelector(backend="cuda", architectures=("sm89",))

FORWARD_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[WeightedMeanForwardProblem, WeightedMeanForwardConfig](
            default=WeightedMeanForwardConfig(max_block_observations=1024, num_warps=4),
            rules=(
                WeightedMeanForwardRule(
                    config=WeightedMeanForwardConfig(max_block_observations=2048, num_warps=8),
                    min_observations=1024,
                    allow_double=False,
                ),
            ),
        ),
    ),
)

BACKWARD_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[WeightedMeanBackwardProblem, WeightedMeanBackwardConfig](
            rules=(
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
