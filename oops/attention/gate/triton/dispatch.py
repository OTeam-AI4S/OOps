# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from functools import lru_cache

from oops.core import TargetDescriptor
from oops.runtime import shared_memory_budget, unsupported

from .profiles import SCHEDULES, requires_tf32_rounding
from .schedule import (
    GateLinearProblem,
    GatePhaseProfile,
    GateProjectionConfig,
    GateProjectionProblem,
)


@lru_cache(maxsize=256)
def _projection_config(problem: GateProjectionProblem, target: TargetDescriptor) -> GateProjectionConfig:
    config = SCHEDULES.projection.select(problem, target)
    fitted = config.fit(problem, shared_memory_budget(target))
    if fitted is None:
        raise unsupported("gate_attention_output", "requires enough shared memory for one projection tile")
    return fitted


@lru_cache(maxsize=256)
def _linear_config(
    profile: GatePhaseProfile[GateLinearProblem, GateProjectionConfig],
    problem: GateLinearProblem,
    target: TargetDescriptor,
) -> GateProjectionConfig:
    config = profile.select(problem, target)
    fitted = config.fit_linear(problem, shared_memory_budget(target))
    if fitted is None:
        raise unsupported("gate_attention_output", "requires enough shared memory for one linear tile")
    return fitted


def _should_round_tf32(precision: str, target: TargetDescriptor) -> bool:
    return precision == "tf32" and requires_tf32_rounding(target)
