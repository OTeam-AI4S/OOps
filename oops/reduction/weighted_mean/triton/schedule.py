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
from functools import lru_cache
from math import prod

import triton

from oops.core import (
    LaunchProfile,
    LaunchProfileDelta,
    TargetDescriptor,
    TargetProfile,
    select_launch_config,
    target_delta_changes_config,
    validate_positive_parameters,
)
from oops.core._math import _require_power_of_two
from oops.runtime.tiles import _require_num_warps


@dataclass(frozen=True, slots=True)
class WeightedMeanForwardProblem:
    rows: int
    observations: int
    work_double: bool
    signed_weights: bool
    nested: bool

    def __post_init__(self) -> None:
        validate_positive_parameters(rows=self.rows)
        if self.observations < 0:
            raise ValueError(f"observations must be non-negative; got {self.observations}")


@dataclass(frozen=True, slots=True)
class WeightedMeanForwardConfig:
    max_block_observations: int = 1024
    num_warps: int = 4

    def __post_init__(self) -> None:
        _require_power_of_two("weighted_mean max_block_observations", self.max_block_observations)
        _require_num_warps("weighted_mean forward num_warps", self.num_warps)


@dataclass(frozen=True, slots=True)
class WeightedMeanForwardRule:
    config: WeightedMeanForwardConfig
    min_observations: int = 0
    max_observations: int | None = None
    allow_double: bool = True

    def can_implement(self, problem: WeightedMeanForwardProblem) -> bool:
        return self.allow_double or not problem.work_double

    def is_preferred(self, problem: WeightedMeanForwardProblem) -> bool:
        if not self.can_implement(problem):
            return False
        if problem.observations < self.min_observations:
            return False
        return self.max_observations is None or problem.observations <= self.max_observations


@dataclass(frozen=True, slots=True)
class WeightedMeanBackwardProblem:
    elements: int
    repeats: int
    work_double: bool
    fused_pair: bool
    nested: bool

    def __post_init__(self) -> None:
        validate_positive_parameters(elements=self.elements, repeats=self.repeats)


@dataclass(frozen=True, slots=True)
class WeightedMeanBackwardConfig:
    max_block_output: int = 512
    max_block_repeats: int = 32
    tile_budget: int = 512
    num_warps: int = 4

    def __post_init__(self) -> None:
        _require_power_of_two("weighted_mean max_block_output", self.max_block_output)
        _require_power_of_two("weighted_mean max_block_repeats", self.max_block_repeats)
        _require_power_of_two("weighted_mean tile_budget", self.tile_budget)
        _require_num_warps("weighted_mean backward num_warps", self.num_warps)


@dataclass(frozen=True, slots=True)
class WeightedMeanBackwardRule:
    config: WeightedMeanBackwardConfig
    min_elements: int = 1
    max_repeats: int | None = None
    require_unbroadcast: bool = False
    allow_double: bool = True

    def can_implement(self, problem: WeightedMeanBackwardProblem) -> bool:
        if not self.allow_double and problem.work_double:
            return False
        if self.require_unbroadcast and problem.repeats > 1:
            return False
        return True

    def is_preferred(self, problem: WeightedMeanBackwardProblem) -> bool:
        if not self.can_implement(problem):
            return False
        if problem.elements < self.min_elements:
            return False
        return self.max_repeats is None or problem.repeats <= self.max_repeats


@dataclass(frozen=True, slots=True)
class WeightedMeanForwardSchedule:
    generic: LaunchProfile[WeightedMeanForwardProblem, WeightedMeanForwardConfig]
    target_deltas: tuple[
        TargetProfile[LaunchProfileDelta[WeightedMeanForwardProblem, WeightedMeanForwardConfig]],
        ...,
    ] = ()

    def resolve(
        self,
        problem: WeightedMeanForwardProblem,
        *,
        target: TargetDescriptor | None = None,
    ) -> WeightedMeanForwardConfig:
        return select_launch_config(problem, self.generic, target=target, target_deltas=self.target_deltas)

    def target_changes_config(self, problem: WeightedMeanForwardProblem) -> bool:
        return target_delta_changes_config(problem, self.generic, self.target_deltas)


@dataclass(frozen=True, slots=True)
class WeightedMeanBackwardSchedule:
    generic: LaunchProfile[WeightedMeanBackwardProblem, WeightedMeanBackwardConfig]
    target_deltas: tuple[
        TargetProfile[LaunchProfileDelta[WeightedMeanBackwardProblem, WeightedMeanBackwardConfig]],
        ...,
    ] = ()

    def resolve(
        self,
        problem: WeightedMeanBackwardProblem,
        *,
        target: TargetDescriptor | None = None,
    ) -> WeightedMeanBackwardConfig:
        return select_launch_config(problem, self.generic, target=target, target_deltas=self.target_deltas)

    def target_changes_config(self, problem: WeightedMeanBackwardProblem) -> bool:
        return target_delta_changes_config(problem, self.generic, self.target_deltas)


@lru_cache(maxsize=256)
def _adjoint_geometry(
    logical: tuple[int, ...],
    owned: tuple[int, ...],
    max_block_output: int,
    max_block_repeats: int,
    tile_budget: int,
) -> tuple[tuple[int, ...], tuple[int, ...], int, int, int, int]:
    repeated = tuple(full if count == 1 else 1 for full, count in zip(logical, owned, strict=True))
    strides = tuple(prod(logical[axis + 1 :]) for axis in range(len(logical)))
    elements = prod(owned)
    repeats = prod(repeated)
    block_repeats = 1 if repeats <= 1 else min(max_block_repeats, triton.next_power_of_2(repeats))
    budget = max(block_repeats, tile_budget)
    block_output = min(max_block_output, max(1, triton.next_power_of_2(elements)), max(1, budget // block_repeats))
    return repeated, strides, elements, repeats, block_repeats, block_output
