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

from ..schedule import (
    CrossEntropyPlan,
    CrossEntropyProblem,
    DistogramCrossEntropyPlan,
    DistogramCrossEntropyProblem,
)
from . import sm80, sm89
from .generic import (
    CROSS_ENTROPY,
    CROSS_ENTROPY_FORWARD_FALLBACK,
    DISTOGRAM_CROSS_ENTROPY,
    DISTOGRAM_FORWARD_FALLBACK,
)
from .sm90 import _has_sector_sized_class_tail, _tune_distogram_row_plan

CROSS_ENTROPY_FORWARD_TARGETS = (*sm80.CROSS_ENTROPY_FORWARD_TARGETS, *sm89.CROSS_ENTROPY_FORWARD_TARGETS)
CROSS_ENTROPY_BACKWARD_TARGETS = (*sm89.CROSS_ENTROPY_BACKWARD_TARGETS,)
DISTOGRAM_FORWARD_TARGETS = (*sm80.DISTOGRAM_FORWARD_TARGETS, *sm89.DISTOGRAM_FORWARD_TARGETS)
DISTOGRAM_BACKWARD_TARGETS = (*sm80.DISTOGRAM_BACKWARD_TARGETS, *sm89.DISTOGRAM_BACKWARD_TARGETS)

__all__ = [
    "CROSS_ENTROPY",
    "DISTOGRAM_CROSS_ENTROPY",
]


@lru_cache(maxsize=1024)
def _cross_entropy_forward_target_changes_plan(problem: CrossEntropyProblem) -> bool:
    return target_delta_changes_config(problem, CROSS_ENTROPY_FORWARD_FALLBACK, CROSS_ENTROPY_FORWARD_TARGETS)


@lru_cache(maxsize=1024)
def _resolve_cross_entropy_forward(
    problem: CrossEntropyProblem, *, target: TargetDescriptor | None
) -> CrossEntropyPlan:
    return select_launch_config(
        problem, CROSS_ENTROPY_FORWARD_FALLBACK, target=target, target_deltas=CROSS_ENTROPY_FORWARD_TARGETS
    ).resolve(problem)


@lru_cache(maxsize=1024)
def _cross_entropy_backward_target_changes_plan(problem: CrossEntropyProblem) -> bool:
    return target_delta_changes_config(problem, CROSS_ENTROPY_FORWARD_FALLBACK, CROSS_ENTROPY_BACKWARD_TARGETS)


@lru_cache(maxsize=1024)
def _resolve_cross_entropy_backward(
    problem: CrossEntropyProblem, *, target: TargetDescriptor | None
) -> CrossEntropyPlan:
    return select_launch_config(
        problem, CROSS_ENTROPY_FORWARD_FALLBACK, target=target, target_deltas=CROSS_ENTROPY_BACKWARD_TARGETS
    ).resolve(problem)


@lru_cache(maxsize=1024)
def _distogram_forward_target_changes_plan(problem: DistogramCrossEntropyProblem) -> bool:
    return _has_sector_sized_class_tail(problem) or target_delta_changes_config(
        problem, DISTOGRAM_FORWARD_FALLBACK, DISTOGRAM_FORWARD_TARGETS
    )


@lru_cache(maxsize=1024)
def _resolve_distogram_forward(
    problem: DistogramCrossEntropyProblem, *, target: TargetDescriptor | None
) -> DistogramCrossEntropyPlan:
    return _tune_distogram_row_plan(
        problem,
        select_launch_config(
            problem, DISTOGRAM_FORWARD_FALLBACK, target=target, target_deltas=DISTOGRAM_FORWARD_TARGETS
        ).resolve(problem),
        target,
    )


@lru_cache(maxsize=1024)
def _distogram_backward_target_changes_plan(problem: DistogramCrossEntropyProblem) -> bool:
    return _has_sector_sized_class_tail(problem) or target_delta_changes_config(
        problem, DISTOGRAM_FORWARD_FALLBACK, DISTOGRAM_BACKWARD_TARGETS
    )


@lru_cache(maxsize=1024)
def _resolve_distogram_backward(
    problem: DistogramCrossEntropyProblem, *, target: TargetDescriptor | None
) -> DistogramCrossEntropyPlan:
    plan = select_launch_config(
        problem, DISTOGRAM_FORWARD_FALLBACK, target=target, target_deltas=DISTOGRAM_BACKWARD_TARGETS
    ).resolve(problem, backward=True)
    return _tune_distogram_row_plan(problem, plan, target)
