# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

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

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))
_HALF_TYPES = (torch.float16, torch.bfloat16)


def _gemm_targets(
    *rules: FactorizedLinearRule[FactorizedLinearConfig],
) -> tuple[TargetProfile[LaunchProfileDelta[FactorizedLinearProblem, FactorizedLinearConfig]], ...]:
    return (TargetProfile(_SM90, LaunchProfileDelta[FactorizedLinearProblem, FactorizedLinearConfig](rules=rules)),)


def _segmented_targets(
    *rules: SegmentedFactorizedLinearRule,
) -> tuple[TargetProfile[LaunchProfileDelta[SegmentedFactorizedLinearProblem, SegmentedFactorizedLinearConfig]], ...]:
    profile = LaunchProfileDelta[SegmentedFactorizedLinearProblem, SegmentedFactorizedLinearConfig](rules=rules)
    return (TargetProfile(_SM90, profile),)


PAIR_PROJECTION_TARGETS = _gemm_targets(
    FactorizedLinearRule(
        FactorizedLinearConfig(128, 128, 64, 4, 3),
        min_rows=65536,
        min_channels=128,
        min_pair_channels=128,
        channel_alignment=16,
        dtypes=_HALF_TYPES,
    ),
    FactorizedLinearRule(
        FactorizedLinearConfig(128, 128, 64, 8, 3),
        min_rows=65536,
        min_channels=128,
        min_pair_channels=128,
        dtypes=_HALF_TYPES,
    ),
    FactorizedLinearRule(FactorizedLinearConfig(128, 128, 16, 4, 3), min_rows=65536, dtypes=_HALF_TYPES),
)

BACKWARD_GEMM_TARGETS = _gemm_targets(
    FactorizedLinearRule(
        FactorizedLinearConfig(128, 256, 32, 8, 4),
        min_rows=65536,
        min_channels=128,
        min_pair_channels=128,
        channel_alignment=16,
        dtypes=_HALF_TYPES,
    ),
    FactorizedLinearRule(
        FactorizedLinearConfig(32, 64, 32, 4, 2),
        min_rows=65536,
        min_channels=128,
        min_pair_channels=128,
        dtypes=(torch.float32,),
    ),
    FactorizedLinearRule(
        FactorizedLinearConfig(128, 256, 32, 8, 3),
        min_rows=65536,
        min_pair_channels=128,
        dtypes=_HALF_TYPES,
    ),
)

WEIGHT_BACKWARD_TARGETS = _gemm_targets(
    FactorizedLinearRule(
        FactorizedLinearConfig(128, 64, 16, 4, 2),
        min_rows=65536,
        min_channels=128,
        min_pair_channels=128,
        dtypes=(torch.float32,),
    ),
    FactorizedLinearRule(
        FactorizedLinearConfig(32, 32, 16, 4, 2),
        max_pair_channels=0,
        dtypes=(torch.float32,),
    ),
    FactorizedLinearRule(
        FactorizedLinearConfig(128, 256, 32, 8, 4),
        min_rows=65536,
        min_channels=128,
        min_pair_channels=128,
        dtypes=_HALF_TYPES,
    ),
    FactorizedLinearRule(
        FactorizedLinearConfig(128, 64, 64, 8, 4),
        min_rows=65536,
        min_channels=64,
        dtypes=_HALF_TYPES,
    ),
)

SEGMENTED_PAIR_PROJECTION_TARGETS = _segmented_targets(
    SegmentedFactorizedLinearRule(
        SegmentedFactorizedLinearConfig(128, 128, 64, 4, 3, 2),
        dtypes=_HALF_TYPES,
        min_pair_rows=65536,
        min_channels=128,
        min_pair_channels=128,
        channel_alignment=16,
    ),
    SegmentedFactorizedLinearRule(
        SegmentedFactorizedLinearConfig(128, 64, 64, 8, 3, 2),
        dtypes=_HALF_TYPES,
        min_pair_rows=65536,
        min_pair_channels=128,
    ),
    SegmentedFactorizedLinearRule(
        SegmentedFactorizedLinearConfig(128, 128, 16, 4, 3, 2),
        dtypes=_HALF_TYPES,
        min_pair_rows=65536,
    ),
)
