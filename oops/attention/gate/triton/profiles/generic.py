# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import LaunchProfile
from oops.runtime import HALF_DTYPES

from ..schedule import (
    GateLinearProblem,
    GateLinearRule,
    GateProjectionConfig,
    GateProjectionProblem,
    GateProjectionRule,
)

PROJECTION_FALLBACK = LaunchProfile[GateProjectionProblem, GateProjectionConfig](
    GateProjectionConfig(64, 32, 64, 4, 3),
    rules=(GateProjectionRule(GateProjectionConfig(64, 64, 64, 4, 3), HALF_DTYPES, min_values=1 << 14),),
)
LINEAR_FORWARD_FALLBACK = LaunchProfile[GateLinearProblem, GateProjectionConfig](
    GateProjectionConfig(64, 32, 64, 4, 3),
    rules=(GateLinearRule(GateProjectionConfig(64, 64, 64, 4, 3), HALF_DTYPES, min_values=1 << 14),),
)
BACKWARD_ACTIVATION_FALLBACK = LaunchProfile[GateLinearProblem, GateProjectionConfig](
    GateProjectionConfig(64, 32, 64, 4, 3),
    rules=(GateLinearRule(GateProjectionConfig(64, 64, 64, 4, 3), HALF_DTYPES, min_values=1 << 14),),
)
