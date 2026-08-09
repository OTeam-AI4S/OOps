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
)
from .generic import SEGMENTED_PAIR_PROJECTION_FALLBACK, SEGMENTED_TOKEN_REDUCTION_FALLBACK

_SM80 = TargetSelector(backend="cuda", architectures=("sm80",))
_HALF_TYPES = (torch.float16, torch.bfloat16)


def _gemm_targets(
    *rules: FactorizedLinearRule[FactorizedLinearConfig],
) -> tuple[TargetProfile[LaunchProfileDelta[FactorizedLinearProblem, FactorizedLinearConfig]], ...]:
    return (TargetProfile(_SM80, LaunchProfileDelta[FactorizedLinearProblem, FactorizedLinearConfig](rules=rules)),)


_ALIGNED_GEMM = FactorizedLinearRule(
    FactorizedLinearConfig(128, 128, 32, 4, 3),
    min_rows=65536,
    min_channels=128,
    min_pair_channels=128,
    channel_alignment=16,
    dtypes=_HALF_TYPES,
)

PAIR_PROJECTION_TARGETS = _gemm_targets(
    FactorizedLinearRule(
        FactorizedLinearConfig(32, 64, 32, 4, 3),
        min_rows=65536,
        min_channels=128,
        max_channels=128,
        dtypes=(torch.float32,),
        min_pair_channels=128,
        max_pair_channels=128,
    ),
    _ALIGNED_GEMM,
    FactorizedLinearRule(
        FactorizedLinearConfig(128, 128, 32, 8, 4),
        min_rows=65536,
        min_channels=128,
        min_pair_channels=128,
        dtypes=_HALF_TYPES,
    ),
    FactorizedLinearRule(
        FactorizedLinearConfig(128, 64, 16, 4, 2),
        min_rows=65536,
        min_channels=64,
        max_pair_channels=127,
        dtypes=_HALF_TYPES,
    ),
    FactorizedLinearRule(
        FactorizedLinearConfig(32, 32, 32, 4, 2),
        dtypes=(torch.bfloat16,),
        unaligned_output_row_bytes=32,
    ),
)

_WIDE_REDUCTION = FactorizedLinearRule(
    FactorizedLinearConfig(128, 128, 64, 8, 3),
    min_rows=65536,
    min_pair_channels=128,
    dtypes=_HALF_TYPES,
)

BACKWARD_GEMM_TARGETS = _gemm_targets(_ALIGNED_GEMM, _WIDE_REDUCTION)

WEIGHT_BACKWARD_TARGETS = _gemm_targets(
    _ALIGNED_GEMM,
    _WIDE_REDUCTION,
    FactorizedLinearRule(
        FactorizedLinearConfig(128, 64, 64, 4, 3),
        channel_alignment=4,
        min_rows=65536,
        min_channels=64,
        max_pair_channels=127,
        dtypes=_HALF_TYPES,
    ),
)

SEGMENTED_PAIR_PROJECTION_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[SegmentedFactorizedLinearProblem, SegmentedFactorizedLinearConfig](
            rules=(
                SegmentedFactorizedLinearRule(
                    replace(SEGMENTED_PAIR_PROJECTION_FALLBACK.default, block_rows=128),
                    dtypes=(torch.bfloat16,),
                    min_channels=128,
                    max_channels=128,
                    min_pair_rows=262144,
                ),
            ),
        ),
    ),
)

_BF16_TOKEN_REDUCTION = replace(SEGMENTED_TOKEN_REDUCTION_FALLBACK.default, block_reduction=128)
SEGMENTED_TOKEN_REDUCTION_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[SegmentedFactorizedLinearProblem, SegmentedFactorizedLinearConfig](
            rules=(
                SegmentedFactorizedLinearRule(
                    _BF16_TOKEN_REDUCTION,
                    dtypes=(torch.bfloat16,),
                ),
            ),
        ),
    ),
)
