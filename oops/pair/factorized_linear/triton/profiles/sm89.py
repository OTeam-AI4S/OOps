# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import replace

import torch

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import (
    FactorizedLinearConfig,
    FactorizedLinearProblem,
    FactorizedLinearRule,
    SegmentedFactorizedLinearConfig,
    SegmentedFactorizedLinearProblem,
    SegmentedFactorizedLinearRule,
    TokenReductionConfig,
)
from .generic import (
    SEGMENTED_PAIR_PROJECTION_FALLBACK,
    SEGMENTED_TOKEN_PROJECTION_FALLBACK,
    SEGMENTED_TOKEN_REDUCTION_FALLBACK,
)

_SM89 = TargetSelector(backend="cuda", architectures=("sm89",))

PAIR_PROJECTION_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[FactorizedLinearProblem, FactorizedLinearConfig](
            rules=(
                FactorizedLinearRule(
                    FactorizedLinearConfig(128, 64, 32, 4, 3),
                    min_rows=65536,
                    dtypes=(torch.float16, torch.bfloat16),
                    min_channels=64,
                ),
                FactorizedLinearRule(
                    FactorizedLinearConfig(64, 64, 32, 4, 2),
                    dtypes=(torch.float32,),
                ),
            ),
            default=FactorizedLinearConfig(64, 64, 32, 4, 3),
        ),
    ),
)

TOKEN_PROJECTION_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[FactorizedLinearProblem, FactorizedLinearConfig](
            rules=(
                FactorizedLinearRule(
                    FactorizedLinearConfig(32, 64, 32, 4, 2),
                    dtypes=(torch.float32,),
                ),
            ),
            default=FactorizedLinearConfig(64, 64, 32, 4, 3),
        ),
    ),
)

TOKEN_REDUCTION_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[FactorizedLinearProblem, TokenReductionConfig](
            rules=(
                FactorizedLinearRule(
                    TokenReductionConfig(block_channels=64, block_reduction=128, num_warps=4, num_stages=2),
                    min_rows=65536,
                    dtypes=(torch.float16, torch.bfloat16),
                ),
            ),
            default=TokenReductionConfig(block_channels=64, block_reduction=64, num_warps=4, num_stages=2),
        ),
    ),
)

BACKWARD_GEMM_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[FactorizedLinearProblem, FactorizedLinearConfig](
            rules=(
                FactorizedLinearRule(
                    FactorizedLinearConfig(128, 64, 32, 4, 3),
                    min_rows=65536,
                    dtypes=(torch.float16, torch.bfloat16),
                ),
            ),
            default=FactorizedLinearConfig(64, 64, 32, 4, 2),
        ),
    ),
)

WEIGHT_BACKWARD_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[FactorizedLinearProblem, FactorizedLinearConfig](
            rules=(
                FactorizedLinearRule(
                    FactorizedLinearConfig(64, 64, 64, 8, 2),
                    min_rows=65536,
                    dtypes=(torch.float16, torch.bfloat16),
                ),
            ),
            default=FactorizedLinearConfig(64, 64, 32, 4, 2),
        ),
    ),
)

SEGMENTED_TOKEN_PROJECTION_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[SegmentedFactorizedLinearProblem, SegmentedFactorizedLinearConfig](
            rules=(
                SegmentedFactorizedLinearRule(
                    replace(SEGMENTED_TOKEN_PROJECTION_FALLBACK.default, block_rows=32, num_stages=2),
                    dtypes=(torch.float32,),
                ),
            ),
            default=replace(SEGMENTED_TOKEN_PROJECTION_FALLBACK.default, num_warps=8, num_stages=2),
        ),
    ),
)

SEGMENTED_PAIR_PROJECTION_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[SegmentedFactorizedLinearProblem, SegmentedFactorizedLinearConfig](
            rules=(
                SegmentedFactorizedLinearRule(
                    replace(SEGMENTED_PAIR_PROJECTION_FALLBACK.default, block_rows=128),
                    dtypes=(torch.float16, torch.bfloat16),
                    min_channels=64,
                    min_pair_rows=65536,
                ),
                SegmentedFactorizedLinearRule(
                    replace(SEGMENTED_PAIR_PROJECTION_FALLBACK.default, num_warps=8, num_stages=2),
                    dtypes=(torch.float32,),
                ),
            ),
            default=replace(SEGMENTED_PAIR_PROJECTION_FALLBACK.default, num_warps=8, num_stages=2),
        ),
    ),
)

SEGMENTED_TOKEN_REDUCTION_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[SegmentedFactorizedLinearProblem, SegmentedFactorizedLinearConfig](
            rules=(
                SegmentedFactorizedLinearRule(
                    replace(SEGMENTED_TOKEN_REDUCTION_FALLBACK.default, block_reduction=128, num_stages=2),
                    dtypes=(torch.float16, torch.bfloat16),
                ),
            ),
        ),
    ),
)
