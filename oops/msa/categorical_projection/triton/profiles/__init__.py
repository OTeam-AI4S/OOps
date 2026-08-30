# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from functools import lru_cache

from oops.core import TargetDescriptor, select_launch_config, target_delta_changes_config

from ..schedule import CategoricalProjectionPlan, CategoricalProjectionProblem
from .generic import BACKWARD_CONTINUOUS_FALLBACK, BACKWARD_WEIGHT_FALLBACK, FALLBACK, SCHEDULE
from .sm80 import BACKWARD_WEIGHT_TARGETS as _SM80_BACKWARD_WEIGHT_TARGETS
from .sm80 import FORWARD_TARGETS as _SM80_FORWARD_TARGETS
from .sm89 import BACKWARD_CONTINUOUS_TARGETS
from .sm89 import BACKWARD_WEIGHT_TARGETS as _SM89_BACKWARD_WEIGHT_TARGETS
from .sm89 import FORWARD_TARGETS as _SM89_FORWARD_TARGETS
from .sm90 import BACKWARD_WEIGHT_TARGETS as _SM90_BACKWARD_WEIGHT_TARGETS
from .sm90 import FORWARD_TARGETS as _SM90_FORWARD_TARGETS

FORWARD_TARGETS = (*_SM80_FORWARD_TARGETS, *_SM89_FORWARD_TARGETS, *_SM90_FORWARD_TARGETS)
BACKWARD_WEIGHT_TARGETS = (
    *_SM80_BACKWARD_WEIGHT_TARGETS,
    *_SM89_BACKWARD_WEIGHT_TARGETS,
    *_SM90_BACKWARD_WEIGHT_TARGETS,
)

__all__ = ["SCHEDULE"]


@lru_cache(maxsize=1024)
def _target_changes_plan(problem: CategoricalProjectionProblem) -> bool:
    return target_delta_changes_config(problem, FALLBACK, FORWARD_TARGETS)


@lru_cache(maxsize=1024)
def _resolve_plan(
    problem: CategoricalProjectionProblem, *, target: TargetDescriptor | None
) -> CategoricalProjectionPlan:
    return select_launch_config(problem, FALLBACK, target=target, target_deltas=FORWARD_TARGETS).resolve(problem)


@lru_cache(maxsize=1024)
def _resolve_backward_continuous_plan(
    problem: CategoricalProjectionProblem, *, target: TargetDescriptor | None
) -> CategoricalProjectionPlan:
    return select_launch_config(
        problem, BACKWARD_CONTINUOUS_FALLBACK, target=target, target_deltas=BACKWARD_CONTINUOUS_TARGETS
    ).resolve(problem)


@lru_cache(maxsize=1024)
def _resolve_backward_weight_plan(
    problem: CategoricalProjectionProblem, *, target: TargetDescriptor | None
) -> CategoricalProjectionPlan:
    return select_launch_config(
        problem, BACKWARD_WEIGHT_FALLBACK, target=target, target_deltas=BACKWARD_WEIGHT_TARGETS
    ).resolve(problem)
