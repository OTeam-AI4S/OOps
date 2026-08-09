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
    SmoothLddtDensePlan,
    SmoothLddtDenseProblem,
    SmoothLddtMaskPlan,
    SmoothLddtMaskProblem,
    SmoothLddtPairDistanceForwardPlan,
    SmoothLddtPairDistancePlan,
    SmoothLddtPairDistanceProblem,
    SmoothLddtSparsePlan,
    SmoothLddtSparseProblem,
)
from . import sm80, sm89, sm90
from .generic import (
    DENSE_FALLBACK,
    MASK_FORWARD_FALLBACK,
    PAIR_DISTANCE_FALLBACK,
    SMOOTH_LDDT_DENSE,
    SMOOTH_LDDT_MASK,
    SMOOTH_LDDT_PAIR_DISTANCE,
    SMOOTH_LDDT_SPARSE,
    SMOOTH_LDDT_SPARSE_COORDS,
    SPARSE_FALLBACK,
)

DENSE_TARGETS = (*sm80.DENSE_TARGETS, *sm89.DENSE_TARGETS)
DENSE_FORWARD_TARGETS = (*sm90.DENSE_FORWARD_TARGETS, *DENSE_TARGETS)
MASK_FORWARD_TARGETS = (*sm80.MASK_FORWARD_TARGETS, *sm89.MASK_FORWARD_TARGETS)
PAIR_DISTANCE_TARGETS = (*sm89.PAIR_DISTANCE_TARGETS,)
SPARSE_TARGETS = (*sm89.SPARSE_TARGETS,)

__all__ = [
    "SMOOTH_LDDT_DENSE",
    "SMOOTH_LDDT_MASK",
    "SMOOTH_LDDT_PAIR_DISTANCE",
    "SMOOTH_LDDT_SPARSE",
    "SMOOTH_LDDT_SPARSE_COORDS",
]


@lru_cache(maxsize=1024)
def _dense_target_changes_plan(problem: SmoothLddtDenseProblem, *, forward: bool = False) -> bool:
    deltas = DENSE_FORWARD_TARGETS if forward else DENSE_TARGETS
    return target_delta_changes_config(problem, DENSE_FALLBACK, deltas)


@lru_cache(maxsize=1024)
def _resolve_dense_plan(
    problem: SmoothLddtDenseProblem, *, target: TargetDescriptor | None, forward: bool = False
) -> SmoothLddtDensePlan:
    deltas = DENSE_FORWARD_TARGETS if forward else DENSE_TARGETS
    return select_launch_config(problem, DENSE_FALLBACK, target=target, target_deltas=deltas).resolve(problem)


@lru_cache(maxsize=1024)
def _mask_forward_target_changes_plan(problem: SmoothLddtMaskProblem) -> bool:
    return target_delta_changes_config(problem, MASK_FORWARD_FALLBACK, MASK_FORWARD_TARGETS)


@lru_cache(maxsize=1024)
def _resolve_mask_forward(problem: SmoothLddtMaskProblem, *, target: TargetDescriptor | None) -> SmoothLddtMaskPlan:
    return select_launch_config(
        problem, MASK_FORWARD_FALLBACK, target=target, target_deltas=MASK_FORWARD_TARGETS
    ).resolve(problem)


@lru_cache(maxsize=1024)
def _resolve_pair_distance_forward(
    problem: SmoothLddtPairDistanceProblem, *, target: TargetDescriptor | None
) -> SmoothLddtPairDistanceForwardPlan:
    return select_launch_config(
        problem, PAIR_DISTANCE_FALLBACK, target=target, target_deltas=PAIR_DISTANCE_TARGETS
    ).resolve_forward(problem)


@lru_cache(maxsize=1024)
def _resolve_pair_distance_plan(
    problem: SmoothLddtPairDistanceProblem, *, target: TargetDescriptor | None
) -> SmoothLddtPairDistancePlan:
    return select_launch_config(
        problem, PAIR_DISTANCE_FALLBACK, target=target, target_deltas=PAIR_DISTANCE_TARGETS
    ).resolve(problem)


@lru_cache(maxsize=1024)
def _resolve_sparse_plan(problem: SmoothLddtSparseProblem, *, target: TargetDescriptor | None) -> SmoothLddtSparsePlan:
    return select_launch_config(problem, SPARSE_FALLBACK, target=target, target_deltas=SPARSE_TARGETS).resolve(problem)
