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

from dataclasses import dataclass

import torch
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.core import (
    LaunchProfile,
    LaunchProfileDelta,
    TargetDescriptor,
    TargetProfile,
    select_launch_candidates,
    select_launch_config,
    target_delta_changes_config,
)
from oops.core._math import _next_power_of_two, _require_power_of_two
from oops.runtime import CUDA_MAX_GRID_X, STANDARD_FLOAT_DTYPES
from oops.runtime.tiles import _require_num_warps

_MAX_RANK_TILE = 128


@dataclass(frozen=True, slots=True)
class MaskedKnnProblem:
    total_points: int
    num_samples: int
    num_neighbors: int
    dtype: torch.dtype

    def __post_init__(self) -> None:
        if torch.compiler.is_compiling():
            torch._check(self.total_points >= 0)
            torch._check(self.num_samples >= 0)
        else:
            if self.total_points < 0:
                raise ValueError("masked kNN total_points must be non-negative")
            if self.num_samples < 0:
                raise ValueError("masked kNN num_samples must be non-negative")
        if self.num_neighbors < 0:
            raise ValueError("masked kNN num_neighbors must be non-negative")
        if self.dtype not in STANDARD_FLOAT_DTYPES:
            raise ValueError("masked kNN dtype must be float16, bfloat16, or float32")

    @property
    def topk(self) -> int:
        # Triton's topk expects a vector result. Mask off the extra slot for k=1.
        return _next_power_of_two(max(2, min(self.num_neighbors, _MAX_RANK_TILE)))


@dataclass(frozen=True, slots=True)
class MaskedKnnConfig:
    block_key: int
    num_warps: int

    def __post_init__(self) -> None:
        _require_power_of_two("masked kNN block_key", self.block_key)
        _require_num_warps("masked kNN num_warps", self.num_warps)


@dataclass(frozen=True, slots=True)
class MaskedKnnBackwardConfig:
    block_edges: int
    num_warps: int

    def __post_init__(self) -> None:
        _require_power_of_two("masked kNN backward block_edges", self.block_edges)
        _require_num_warps("masked kNN backward num_warps", self.num_warps)


@dataclass(frozen=True, slots=True)
class MaskedKnnRule:
    config: MaskedKnnConfig
    max_topk: int
    dtypes: tuple[torch.dtype, ...] | None = None
    min_topk: int = 1
    min_points_per_sample: int = 0
    max_total_points: int | None = None

    def __post_init__(self) -> None:
        if self.max_topk <= 0 or self.max_topk & (self.max_topk - 1) or self.max_topk > 128:
            raise ValueError("masked kNN max_topk must be a power of two no larger than 128")
        if self.min_topk < 1 or self.min_topk & (self.min_topk - 1) or self.min_topk > self.max_topk:
            raise ValueError("masked kNN min_topk must be a power of two no larger than max_topk")
        if self.min_points_per_sample < 0:
            raise ValueError("masked kNN min_points_per_sample must be non-negative")
        if self.max_total_points is not None and self.max_total_points < 1:
            raise ValueError("masked kNN max_total_points must be positive or None")
        if self.max_topk > self.config.block_key:
            raise ValueError("masked kNN rule exceeds its config's block_key")
        if self.dtypes is not None and not self.dtypes:
            raise ValueError("masked kNN rule dtypes must be None or non-empty")

    def can_implement(self, problem: MaskedKnnProblem) -> bool:
        return problem.topk <= self.config.block_key and (self.dtypes is None or problem.dtype in self.dtypes)

    def is_preferred(self, problem: MaskedKnnProblem) -> bool:
        return (
            self.can_implement(problem)
            and self.min_topk <= problem.topk <= self.max_topk
            and (
                self.min_points_per_sample == 0
                or statically_known_true(problem.total_points >= problem.num_samples * self.min_points_per_sample)
            )
            and (self.max_total_points is None or statically_known_true(problem.total_points <= self.max_total_points))
        )


@dataclass(frozen=True, slots=True)
class MaskedKnnBackwardRule:
    config: MaskedKnnBackwardConfig
    min_neighbors: int = 0
    max_neighbors: int | None = None
    min_total_points: int = 0
    max_total_points: int | None = None
    dtypes: tuple[torch.dtype, ...] | None = None

    def can_implement(self, problem: MaskedKnnProblem) -> bool:
        return self.dtypes is None or problem.dtype in self.dtypes

    def is_preferred(self, problem: MaskedKnnProblem) -> bool:
        return (
            self.can_implement(problem)
            and problem.num_neighbors >= self.min_neighbors
            and (self.max_neighbors is None or problem.num_neighbors <= self.max_neighbors)
            and (self.min_total_points == 0 or statically_known_true(problem.total_points >= self.min_total_points))
            and (self.max_total_points is None or statically_known_true(problem.total_points <= self.max_total_points))
        )


@dataclass(frozen=True, slots=True)
class MaskedKnnPlan:
    problem: MaskedKnnProblem
    config: MaskedKnnConfig
    grid: tuple[int] | None
    topk: int

    def grid_fits(self) -> bool:
        return self.grid is None or (0 < self.grid[0] <= CUDA_MAX_GRID_X)


MaskedKnnDeltas = tuple[TargetProfile[LaunchProfileDelta[MaskedKnnProblem, MaskedKnnConfig]], ...]
MaskedKnnBackwardDeltas = tuple[TargetProfile[LaunchProfileDelta[MaskedKnnProblem, MaskedKnnBackwardConfig]], ...]


@dataclass(frozen=True, slots=True, eq=False)
class MaskedKnnSchedule:
    forward: LaunchProfile[MaskedKnnProblem, MaskedKnnConfig]
    forward_deltas: MaskedKnnDeltas = ()
    backward_atomic: LaunchProfile[MaskedKnnProblem, MaskedKnnBackwardConfig] = LaunchProfile(
        default=MaskedKnnBackwardConfig(block_edges=128, num_warps=4)
    )
    backward_atomic_deltas: MaskedKnnBackwardDeltas = ()
    backward_deterministic: LaunchProfile[MaskedKnnProblem, MaskedKnnBackwardConfig] = LaunchProfile(
        default=MaskedKnnBackwardConfig(block_edges=64, num_warps=2)
    )
    backward_deterministic_deltas: MaskedKnnBackwardDeltas = ()

    def resolve(
        self,
        problem: MaskedKnnProblem,
        *,
        target: TargetDescriptor | None,
    ) -> MaskedKnnPlan:
        plan = _make_plan(
            problem, select_launch_config(problem, self.forward, target=target, target_deltas=self.forward_deltas)
        )
        if not plan.grid_fits():
            raise ValueError("masked kNN has no launchable forward plan")
        return plan

    def resolve_backward_atomic(
        self,
        problem: MaskedKnnProblem,
        *,
        target: TargetDescriptor | None,
    ) -> MaskedKnnBackwardConfig:
        return select_launch_config(
            problem,
            self.backward_atomic,
            target=target,
            target_deltas=self.backward_atomic_deltas,
        )

    def resolve_backward_deterministic(
        self,
        problem: MaskedKnnProblem,
        *,
        target: TargetDescriptor | None,
    ) -> MaskedKnnBackwardConfig:
        return select_launch_config(
            problem,
            self.backward_deterministic,
            target=target,
            target_deltas=self.backward_deterministic_deltas,
        )

    def supports(self, problem: MaskedKnnProblem) -> bool:
        if problem.num_neighbors == 0:
            return True
        forward = all(
            problem.topk <= config.block_key
            for config in select_launch_candidates(problem, self.forward, target_deltas=self.forward_deltas)
        )
        return forward

    def target_changes_plan(self, problem: MaskedKnnProblem) -> bool:
        return target_delta_changes_config(problem, self.forward, self.forward_deltas)


def _make_plan(problem: MaskedKnnProblem, config: MaskedKnnConfig) -> MaskedKnnPlan:
    return MaskedKnnPlan(
        problem=problem,
        config=config,
        grid=(
            None
            if problem.num_neighbors == 0 or problem.total_points == 0
            else (min(problem.total_points, CUDA_MAX_GRID_X),)
        ),
        topk=problem.topk,
    )
