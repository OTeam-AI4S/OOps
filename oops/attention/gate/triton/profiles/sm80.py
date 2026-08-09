# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import replace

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
from . import generic

_SM80 = TargetSelector(backend="cuda", architectures=("sm80",))
_HALF_LARGE = GateProjectionConfig(64, 128, 64, 4, 3)

PROJECTION_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[GateProjectionProblem, GateProjectionConfig](
            rules=(
                GateProjectionRule(_HALF_LARGE, HALF_DTYPES, min_values=1 << 18),
                GateProjectionRule(
                    replace(generic.PROJECTION_FALLBACK.default, block_gate=128, block_reduction=16),
                    (torch.float32,),
                    min_values=1 << 21,
                ),
            )
        ),
    ),
)
LINEAR_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[GateLinearProblem, GateProjectionConfig](
            rules=(
                GateLinearRule(_HALF_LARGE, HALF_DTYPES, min_values=1 << 18),
                GateLinearRule(
                    replace(generic.LINEAR_FORWARD_FALLBACK.default, block_gate=128, block_reduction=16),
                    (torch.float32,),
                    min_values=1 << 21,
                ),
            )
        ),
    ),
)
