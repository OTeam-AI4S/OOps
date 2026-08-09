# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import LaunchProfile

from ..schedule import (
    NormProjectionProblem,
    NormProjectionRule,
    ParameterBackwardConfig,
    ParameterReductionConfig,
    RowConfig,
)

ROW_FALLBACK = LaunchProfile[NormProjectionProblem, RowConfig](
    RowConfig(
        block_rows=16,
        num_warps=1,
        num_stages=1,
    ),
    rules=(
        NormProjectionRule(RowConfig(16, 8, 1), min_pair_channels=513),
        NormProjectionRule(RowConfig(16, 4, 1), min_pair_channels=257),
    ),
)

PARAMETER_REDUCTION_FALLBACK = LaunchProfile[NormProjectionProblem, ParameterReductionConfig](
    ParameterReductionConfig(block_columns=16, block_splits=32, num_warps=4, num_stages=1)
)

PARAMETER_BACKWARD_FALLBACK = LaunchProfile[NormProjectionProblem, ParameterBackwardConfig](
    ParameterBackwardConfig(
        block_rows=64,
        block_channels=32,
        num_warps=1,
        num_stages=1,
    )
)
