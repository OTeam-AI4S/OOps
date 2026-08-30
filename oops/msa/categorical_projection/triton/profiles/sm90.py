# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import (
    CategoricalProjectionConfig,
    CategoricalProjectionProblem,
    CategoricalProjectionRule,
    CategoricalProjectionSchedule,
)

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))

FORWARD_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[CategoricalProjectionProblem, CategoricalProjectionSchedule](
            default=CategoricalProjectionSchedule(
                CategoricalProjectionConfig(block_rows=32, block_channels=64, num_warps=1)
            ),
        ),
    ),
)

BACKWARD_WEIGHT_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[CategoricalProjectionProblem, CategoricalProjectionSchedule](
            default=CategoricalProjectionSchedule(
                CategoricalProjectionConfig(block_rows=64, block_channels=32, num_warps=2, max_splits=2048),
                min_dot_block=True,
                split_rows=True,
            ),
            rules=(
                CategoricalProjectionRule(
                    CategoricalProjectionSchedule(
                        CategoricalProjectionConfig(block_rows=128, block_channels=32, num_warps=4, max_splits=2048),
                        min_dot_block=True,
                        split_rows=True,
                    ),
                    max_channels=64,
                ),
            ),
        ),
    ),
)
