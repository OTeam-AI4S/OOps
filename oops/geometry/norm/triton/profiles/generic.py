# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import LaunchProfile, LaunchProfileDelta

from ..schedule import SmoothedVectorNormConfig, SmoothedVectorNormProblem, SmoothedVectorNormRule

_WIDTH_RULES = (
    SmoothedVectorNormRule(SmoothedVectorNormConfig(block_channels=1, block_rows=128, num_warps=4), max_width=1),
    SmoothedVectorNormRule(SmoothedVectorNormConfig(block_channels=2, block_rows=64, num_warps=4), max_width=2),
    SmoothedVectorNormRule(SmoothedVectorNormConfig(block_channels=4, block_rows=32, num_warps=4), max_width=4),
    SmoothedVectorNormRule(SmoothedVectorNormConfig(block_channels=8, block_rows=16, num_warps=4), max_width=8),
    SmoothedVectorNormRule(SmoothedVectorNormConfig(block_channels=16, block_rows=8, num_warps=4), max_width=16),
    SmoothedVectorNormRule(SmoothedVectorNormConfig(block_channels=32, block_rows=4, num_warps=4), max_width=32),
    SmoothedVectorNormRule(SmoothedVectorNormConfig(block_channels=64, block_rows=2, num_warps=4), max_width=64),
    SmoothedVectorNormRule(SmoothedVectorNormConfig(block_channels=128, block_rows=1, num_warps=4), max_width=128),
)

SMOOTHED_VECTOR_NORM_DENSE_FORWARD_FALLBACK = LaunchProfile[SmoothedVectorNormProblem, SmoothedVectorNormConfig](
    default=SmoothedVectorNormConfig(block_channels=256, block_rows=1, num_warps=4),
    rules=_WIDTH_RULES,
)

SMOOTHED_VECTOR_NORM_DENSE_BACKWARD_FALLBACK = LaunchProfile[SmoothedVectorNormProblem, SmoothedVectorNormConfig](
    default=SmoothedVectorNormConfig(block_channels=256, block_rows=1, num_warps=4),
    rules=_WIDTH_RULES,
)

SMOOTHED_VECTOR_NORM_RAGGED_FALLBACK = LaunchProfile[SmoothedVectorNormProblem, SmoothedVectorNormConfig](
    default=SmoothedVectorNormConfig(block_channels=256, block_rows=1, num_warps=4),
    rules=_WIDTH_RULES,
)

# Let one CTA cover several vectors when a row is narrow. A wide row can stay
# resident for both the norm reduction and the gradient writeback.
MULTI_ROW_TILES = LaunchProfileDelta[SmoothedVectorNormProblem, SmoothedVectorNormConfig](
    default=SmoothedVectorNormConfig(block_channels=2048, block_rows=1),
    rules=tuple(
        SmoothedVectorNormRule(
            SmoothedVectorNormConfig(block_channels=width, block_rows=(512 if width <= 8 else 1024) // width),
            max_width=width,
        )
        for width in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
    ),
)
