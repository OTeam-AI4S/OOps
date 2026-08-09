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

_SM89 = TargetSelector(backend="cuda", architectures=("sm89",))
_SMALL_DEFAULT = GateProjectionConfig(
    block_rows=32, block_gate=32, block_reduction=32, num_warps=4, num_stages=2, prefer_flat_grid=True
)
_HALF_MEDIUM = GateProjectionConfig(64, 64, 64, 4, 2, prefer_flat_grid=True)
_HALF_LARGE = GateProjectionConfig(64, 128, 64, 4, 2)
_FP32_MEDIUM = GateProjectionConfig(64, 64, 32, 4, 2, prefer_flat_grid=True)

PROJECTION_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[GateProjectionProblem, GateProjectionConfig](
            default=_SMALL_DEFAULT,
            rules=(
                GateProjectionRule(_HALF_LARGE, HALF_DTYPES, min_values=1 << 17),
                GateProjectionRule(_HALF_MEDIUM, HALF_DTYPES, min_values=1 << 14),
                GateProjectionRule(_FP32_MEDIUM, (torch.float32,), min_values=1 << 15),
            ),
        ),
    ),
)
LINEAR_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[GateLinearProblem, GateProjectionConfig](
            default=_SMALL_DEFAULT,
            rules=(
                GateLinearRule(_HALF_LARGE, HALF_DTYPES, min_values=1 << 17),
                GateLinearRule(_HALF_MEDIUM, HALF_DTYPES, min_values=1 << 14),
                GateLinearRule(_FP32_MEDIUM, (torch.float32,), min_values=1 << 15),
            ),
        ),
    ),
)
