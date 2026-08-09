# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import (
    AdaptiveLayerNormBackwardConfig,
    AdaptiveLayerNormForwardRule,
    AdaptiveLayerNormProblem,
    ProjectionConfig,
)
from .generic import ALIGNED_BACKWARD, ALIGNED_HALF_FORWARD

_SM80 = TargetSelector(backend="cuda", architectures=("sm80",))

FORWARD_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[AdaptiveLayerNormProblem, ProjectionConfig](
            rules=(
                ALIGNED_HALF_FORWARD,
                AdaptiveLayerNormForwardRule(
                    ProjectionConfig(32, 64, 64, 4, 2),
                    min_tiles_per_sm=1,
                    dtypes=(torch.float32,),
                ),
            )
        ),
    ),
)

BACKWARD_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[AdaptiveLayerNormProblem, AdaptiveLayerNormBackwardConfig](rules=ALIGNED_BACKWARD),
    ),
)
