# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import SmoothedVectorNormConfig, SmoothedVectorNormProblem, SmoothedVectorNormRule

_SM89 = TargetSelector(backend="cuda", architectures=("sm89",))

_DENSE_FORWARD = LaunchProfileDelta[SmoothedVectorNormProblem, SmoothedVectorNormConfig](
    rules=(
        SmoothedVectorNormRule(
            SmoothedVectorNormConfig(block_channels=512, block_rows=1, num_warps=8),
            min_width=512,
        ),
    )
)
_DENSE_BACKWARD = LaunchProfileDelta[SmoothedVectorNormProblem, SmoothedVectorNormConfig](
    rules=(
        SmoothedVectorNormRule(
            SmoothedVectorNormConfig(block_channels=512, block_rows=1, num_warps=8),
            min_width=512,
        ),
    )
)
_RAGGED = LaunchProfileDelta[SmoothedVectorNormProblem, SmoothedVectorNormConfig](
    rules=(
        SmoothedVectorNormRule(
            SmoothedVectorNormConfig(block_channels=512, block_rows=1, num_warps=8),
            min_width=512,
        ),
    )
)

DENSE_FORWARD_TARGETS = (TargetProfile(_SM89, _DENSE_FORWARD),)
DENSE_BACKWARD_TARGETS = (TargetProfile(_SM89, _DENSE_BACKWARD),)
RAGGED_TARGETS = (TargetProfile(_SM89, _RAGGED),)
