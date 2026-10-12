# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import LaunchProfile

from ..schedule import (
    WeightedMeanBackwardConfig,
    WeightedMeanBackwardProblem,
    WeightedMeanBackwardRule,
    WeightedMeanForwardConfig,
    WeightedMeanForwardProblem,
    WeightedMeanForwardRule,
)

FORWARD_PROFILE = LaunchProfile[WeightedMeanForwardProblem, WeightedMeanForwardConfig](
    default=WeightedMeanForwardConfig(max_block_observations=1024, num_warps=4),
    rules=(
        WeightedMeanForwardRule(
            config=WeightedMeanForwardConfig(max_block_observations=2048, num_warps=8),
            min_observations=1024,
            allow_double=False,
        ),
    ),
)

BACKWARD_PROFILE = LaunchProfile[WeightedMeanBackwardProblem, WeightedMeanBackwardConfig](
    default=WeightedMeanBackwardConfig(max_block_output=256, max_block_repeats=32, tile_budget=512, num_warps=4),
    rules=(
        WeightedMeanBackwardRule(
            config=WeightedMeanBackwardConfig(max_block_output=512, max_block_repeats=1, tile_budget=512, num_warps=4),
            require_unbroadcast=True,
        ),
    ),
)
