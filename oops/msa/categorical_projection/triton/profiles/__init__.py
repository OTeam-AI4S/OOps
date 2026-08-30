# OOps
# Copyright (C) 2026-Present  Valhalla Technology

# This file is part of OOps.

# OOps is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# any later version.

# OOps is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://oops.valtech.ai/about/license-faq/>.

from __future__ import annotations

from functools import lru_cache

from oops.core import TargetDescriptor, select_launch_config, target_delta_changes_config

from ..schedule import CategoricalProjectionPlan, CategoricalProjectionProblem
from .generic import BACKWARD_CONTINUOUS_FALLBACK, BACKWARD_WEIGHT_FALLBACK, FALLBACK, SCHEDULE
from .sm80 import FORWARD_TARGETS as _SM80_FORWARD_TARGETS
from .sm89 import BACKWARD_CONTINUOUS_TARGETS, BACKWARD_WEIGHT_TARGETS
from .sm89 import FORWARD_TARGETS as _SM89_FORWARD_TARGETS

FORWARD_TARGETS = (*_SM80_FORWARD_TARGETS, *_SM89_FORWARD_TARGETS)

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
