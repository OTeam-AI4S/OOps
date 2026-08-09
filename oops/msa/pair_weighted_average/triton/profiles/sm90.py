# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector
from oops.runtime.weight_gradient import WeightGradientConfig

from ..schedule import WeightsConfig, WeightsProblem

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))

WEIGHTS_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[WeightsProblem, WeightsConfig](
            default=WeightsConfig(block_heads=8, block_keys=256, num_warps=4)
        ),
    ),
)
DENSE_PROJECTION_ROWS_TARGETS = (TargetProfile(_SM90, (64, 64, 4)),)
DENSE_ROW_BYTES_TARGETS = (TargetProfile(_SM90, 16),)
DENSE_IEEE_WEIGHT_GRADIENT_TARGETS = (TargetProfile(_SM90, WeightGradientConfig(64, 64, 32, 8, 3)),)
DENSE_WEIGHT_GRADIENT_TARGETS = (
    TargetProfile(_SM90, (WeightGradientConfig(32, 64, 64, 4, 3), WeightGradientConfig(128, 64, 32, 4, 3))),
)
DENSE_NORMALIZED_GRADIENT_TARGETS = (TargetProfile(_SM90, ((128, 64, 8, 1), (128, 32, 4, 1))),)
