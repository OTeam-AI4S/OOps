# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import LaunchProfile

from ..schedule import CategoricalProjectionConfig, CategoricalProjectionProblem, CategoricalProjectionSchedule

SCHEDULE = CategoricalProjectionSchedule(CategoricalProjectionConfig())
BACKWARD_CONTINUOUS_SCHEDULE = CategoricalProjectionSchedule(
    CategoricalProjectionConfig(block_rows=128, block_channels=64, num_warps=4),
    min_dot_block=True,
)
BACKWARD_WEIGHT_SCHEDULE = CategoricalProjectionSchedule(
    CategoricalProjectionConfig(block_rows=64, block_channels=64, num_warps=4, max_splits=64),
    min_dot_block=True,
    split_rows=True,
)

FALLBACK = LaunchProfile[CategoricalProjectionProblem, CategoricalProjectionSchedule](SCHEDULE)
BACKWARD_CONTINUOUS_FALLBACK = LaunchProfile[CategoricalProjectionProblem, CategoricalProjectionSchedule](
    BACKWARD_CONTINUOUS_SCHEDULE
)
BACKWARD_WEIGHT_FALLBACK = LaunchProfile[CategoricalProjectionProblem, CategoricalProjectionSchedule](
    BACKWARD_WEIGHT_SCHEDULE
)
