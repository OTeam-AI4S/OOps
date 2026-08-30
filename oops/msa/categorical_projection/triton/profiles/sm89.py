# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import (
    CategoricalProjectionConfig,
    CategoricalProjectionProblem,
    CategoricalProjectionRule,
    CategoricalProjectionSchedule,
)

_SM89 = TargetSelector(backend="cuda", architectures=("sm89",))

FORWARD_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[CategoricalProjectionProblem, CategoricalProjectionSchedule](
            rules=(
                CategoricalProjectionRule(
                    CategoricalProjectionSchedule(
                        CategoricalProjectionConfig(block_rows=128, block_channels=64, num_warps=4)
                    ),
                    min_rows=1 << 14,
                    dtypes=(torch.float16, torch.bfloat16, torch.float32),
                ),
            )
        ),
    ),
)

BACKWARD_CONTINUOUS_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[CategoricalProjectionProblem, CategoricalProjectionSchedule](
            default=CategoricalProjectionSchedule(
                CategoricalProjectionConfig(block_rows=128, block_channels=64, num_warps=4),
                min_dot_block=True,
            ),
        ),
    ),
)

BACKWARD_WEIGHT_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[CategoricalProjectionProblem, CategoricalProjectionSchedule](
            default=CategoricalProjectionSchedule(
                CategoricalProjectionConfig(block_rows=64, block_channels=64, num_warps=4, max_splits=128),
                min_dot_block=True,
                split_rows=True,
            ),
        ),
    ),
)
