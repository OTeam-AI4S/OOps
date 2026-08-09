# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector
from oops.runtime import HALF_DTYPES

from ..schedule import (
    GateLinearProblem,
    GateLinearRule,
    GateProjectionConfig,
    GateProjectionProblem,
    GateProjectionRule,
)

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))
_HALF_LARGE = GateProjectionConfig(64, 128, 64, 4, 3)
_HALF_MEDIUM = GateProjectionConfig(64, 64, 64, 4, 3)
_FP32_LARGE = GateProjectionConfig(64, 128, 32, 4, 3)

PROJECTION_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[GateProjectionProblem, GateProjectionConfig](
            rules=(
                GateProjectionRule(_HALF_LARGE, HALF_DTYPES, min_values=1 << 18),
                GateProjectionRule(_HALF_MEDIUM, HALF_DTYPES, min_values=1 << 14),
                GateProjectionRule(_FP32_LARGE, (torch.float32,), min_values=1 << 18),
            )
        ),
    ),
)
LINEAR_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[GateLinearProblem, GateProjectionConfig](
            rules=(
                GateLinearRule(_HALF_LARGE, HALF_DTYPES, min_values=1 << 18),
                GateLinearRule(_HALF_MEDIUM, HALF_DTYPES, min_values=1 << 14),
                GateLinearRule(_FP32_LARGE, (torch.float32,), min_values=1 << 18),
            )
        ),
    ),
)
