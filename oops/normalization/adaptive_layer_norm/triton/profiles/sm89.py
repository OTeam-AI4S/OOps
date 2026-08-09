# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector
from oops.runtime.weight_gradient import WeightGradientConfig

from ..schedule import (
    AdaptiveLayerNormBackwardConfig,
    AdaptiveLayerNormBackwardRule,
    AdaptiveLayerNormForwardRule,
    AdaptiveLayerNormProblem,
    ProjectionConfig,
)
from .generic import ALIGNED_HALF_FORWARD, half_backward_rule

_SM89 = TargetSelector(backend="cuda", architectures=("sm89",))

FORWARD_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[AdaptiveLayerNormProblem, ProjectionConfig](
            rules=(
                ALIGNED_HALF_FORWARD,
                AdaptiveLayerNormForwardRule(
                    ProjectionConfig(32, 64, 64, 4, 2),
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
        _SM89,
        LaunchProfileDelta[AdaptiveLayerNormProblem, AdaptiveLayerNormBackwardConfig](
            rules=(
                half_backward_rule(WeightGradientConfig(128, 128, 32, 4, 3), reduction=32),
                AdaptiveLayerNormBackwardRule(
                    AdaptiveLayerNormBackwardConfig(
                        tile_elements=2048,
                        max_block_rows=32,
                        max_partial_blocks=1024,
                        num_warps=4,
                        projection_tile=32,
                        projection_num_warps=4,
                        parameter_block=256,
                        parameter_num_warps=4,
                    ),
                    min_hidden_size=128,
                ),
            )
        ),
    ),
)
