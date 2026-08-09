# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch

from oops.core import LaunchProfile
from oops.runtime import HALF_DTYPES
from oops.runtime.weight_gradient import WeightGradientConfig

from ..schedule import (
    AdaptiveLayerNormBackwardConfig,
    AdaptiveLayerNormBackwardRule,
    AdaptiveLayerNormForwardRule,
    AdaptiveLayerNormProblem,
    ProjectionConfig,
)

FORWARD_DEFAULT = ProjectionConfig(
    block_rows=16,
    block_channels=64,
    block_reduction=32,
    num_warps=4,
    num_stages=2,
)
BACKWARD_DEFAULT = AdaptiveLayerNormBackwardConfig()

FORWARD_FALLBACK = LaunchProfile[AdaptiveLayerNormProblem, ProjectionConfig](FORWARD_DEFAULT)
BACKWARD_FALLBACK = LaunchProfile[AdaptiveLayerNormProblem, AdaptiveLayerNormBackwardConfig](BACKWARD_DEFAULT)


def half_backward_rule(
    gradient: WeightGradientConfig, *, min_weight_tiles_per_sm: int = 0, alignment: int = 8, reduction: int = 64
) -> AdaptiveLayerNormBackwardRule:
    return AdaptiveLayerNormBackwardRule(
        AdaptiveLayerNormBackwardConfig(
            max_partial_blocks=512,
            projection_tile=128,
            projection_reduction=reduction,
            weight_gradient=gradient,
        ),
        min_rows=512 if alignment > 1 else 1024,
        min_hidden_size=128,
        min_conditioning_size=128,
        min_weight_tiles_per_sm=min_weight_tiles_per_sm,
        alignment=alignment,
        dtypes=HALF_DTYPES,
    )


def float_backward_rule(
    gradient: WeightGradientConfig, *, min_weight_tiles_per_sm: int = 0
) -> AdaptiveLayerNormBackwardRule:
    return AdaptiveLayerNormBackwardRule(
        AdaptiveLayerNormBackwardConfig(
            projection_tile=64,
            projection_reduction=16,
            projection_num_warps=2,
            weight_gradient=gradient,
        ),
        min_rows=512,
        min_hidden_size=128,
        min_conditioning_size=128,
        min_weight_tiles_per_sm=min_weight_tiles_per_sm,
        alignment=8,
        dtypes=(torch.float32,),
    )


ALIGNED_HALF_FORWARD = AdaptiveLayerNormForwardRule(
    ProjectionConfig(64, 64, 64, 4, 3),
    min_tiles_per_sm=1,
    min_conditioning_size=64,
    alignment=8,
    dtypes=HALF_DTYPES,
)

# Keep two waves of output tiles before widening a weight tile without splitting the reduction.
ALIGNED_FLOAT_BACKWARD = (
    float_backward_rule(WeightGradientConfig(128, 64, 32, 4, 3), min_weight_tiles_per_sm=2),
    float_backward_rule(WeightGradientConfig(64, 64, 16, 2, 3)),
)
ALIGNED_BACKWARD = (
    *ALIGNED_FLOAT_BACKWARD,
    half_backward_rule(WeightGradientConfig(128, 128, 64, 4, 3), min_weight_tiles_per_sm=2),
    half_backward_rule(WeightGradientConfig(64, 64, 64, 4, 3)),
)
