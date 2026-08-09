# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector
from oops.runtime.weight_gradient import WeightGradientConfig

from ..schedule import (
    AdaptiveLayerNormBackwardConfig,
    AdaptiveLayerNormForwardRule,
    AdaptiveLayerNormProblem,
    ProjectionConfig,
)
from .generic import ALIGNED_FLOAT_BACKWARD, ALIGNED_HALF_FORWARD, half_backward_rule

SM90 = TargetSelector(backend="cuda", architectures=("sm90",))

FORWARD_TARGETS = (
    TargetProfile(
        SM90,
        LaunchProfileDelta[AdaptiveLayerNormProblem, ProjectionConfig](
            rules=(
                ALIGNED_HALF_FORWARD,
                AdaptiveLayerNormForwardRule(
                    ProjectionConfig(128, 32, 32, 4, 3),
                    min_tiles_per_sm=1,
                    min_conditioning_size=512,
                    alignment=8,
                    dtypes=(torch.float32,),
                ),
                AdaptiveLayerNormForwardRule(
                    ProjectionConfig(64, 32, 32, 4, 3),
                    min_tiles_per_sm=1,
                    min_conditioning_size=256,
                    alignment=8,
                    dtypes=(torch.float32,),
                ),
                AdaptiveLayerNormForwardRule(
                    ProjectionConfig(32, 64, 64, 4, 3),
                    min_tiles_per_sm=1,
                    min_conditioning_size=64,
                    dtypes=(torch.float16, torch.bfloat16, torch.float32),
                ),
            )
        ),
    ),
)

BACKWARD_TARGETS = (
    TargetProfile(
        SM90,
        LaunchProfileDelta[AdaptiveLayerNormProblem, AdaptiveLayerNormBackwardConfig](
            rules=(
                *ALIGNED_FLOAT_BACKWARD,
                half_backward_rule(WeightGradientConfig(128, 128, 64, 4, 3)),
                half_backward_rule(WeightGradientConfig(64, 128, 64, 4, 3), alignment=1, reduction=32),
            )
        ),
    ),
)
