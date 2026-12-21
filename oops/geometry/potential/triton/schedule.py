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

import torch

from oops.core import (
    LaunchProfile,
    LaunchProfileDelta,
    TargetDescriptor,
    TargetProfile,
    select_launch_config,
    validate_positive_parameters,
)
from oops.core._math import _ceil_div, _require_power_of_two
from oops.runtime import CUDA_MAX_GRID_X
from oops.runtime.tiles import _require_num_warps


@dataclass(frozen=True, slots=True)
class LinearFlatBottomProblem:
    elements: int
    rank: int
    dtype: torch.dtype
    backward: bool = False

    def __post_init__(self) -> None:
        validate_positive_parameters(elements=self.elements, rank=self.rank)


@dataclass(frozen=True, slots=True)
class LinearFlatBottomConfig:
    block_elements: int = 512
    num_warps: int = 4
    persistent_waves: int = 8

    def __post_init__(self) -> None:
        _require_power_of_two("linear_flat_bottom block_elements", self.block_elements)
        if self.block_elements < 32:
            raise ValueError("linear_flat_bottom block_elements must be at least 32")
        _require_num_warps("linear_flat_bottom num_warps", self.num_warps)
        validate_positive_parameters(persistent_waves=self.persistent_waves)


@dataclass(frozen=True, slots=True)
class LinearFlatBottomRule:
    config: LinearFlatBottomConfig
    min_elements: int = 0
    max_rank: int | None = None
    backward: bool | None = None
    dtypes: tuple[torch.dtype, ...] | None = None

    def can_implement(self, problem: LinearFlatBottomProblem) -> bool:
        if self.dtypes is not None and problem.dtype not in self.dtypes:
            return False
        if self.backward is not None and problem.backward is not self.backward:
            return False
        return self.max_rank is None or problem.rank <= self.max_rank

    def is_preferred(self, problem: LinearFlatBottomProblem) -> bool:
        return self.can_implement(problem) and problem.elements >= self.min_elements


@dataclass(frozen=True, slots=True)
class LinearFlatBottomPlan:
    problem: LinearFlatBottomProblem
    config: LinearFlatBottomConfig
    block_elements: int
    num_warps: int
    programs: int


@dataclass(frozen=True, slots=True, eq=False)
class LinearFlatBottomSchedule:
    generic: LaunchProfile[LinearFlatBottomProblem, LinearFlatBottomConfig]
    target_deltas: tuple[TargetProfile[LaunchProfileDelta[LinearFlatBottomProblem, LinearFlatBottomConfig]], ...] = ()

    def resolve(
        self,
        problem: LinearFlatBottomProblem,
        *,
        target: TargetDescriptor | None = None,
    ) -> LinearFlatBottomPlan:
        if not torch.compiler.is_compiling():
            return _cached_linear_flat_bottom_plan(self, problem, target)
        return _resolve_linear_flat_bottom_plan(self, problem, target)


def _persistent_program_count(total_tiles: int, multiprocessor_count: int, waves: int) -> int:
    return min(max(total_tiles, 1), multiprocessor_count * waves, CUDA_MAX_GRID_X)


def _resolve_linear_flat_bottom_plan(
    schedule: LinearFlatBottomSchedule,
    problem: LinearFlatBottomProblem,
    target: TargetDescriptor | None,
) -> LinearFlatBottomPlan:
    config = select_launch_config(problem, schedule.generic, target=target, target_deltas=schedule.target_deltas)
    multiprocessor_count = (target.resources.multiprocessor_count if target is not None else None) or 128
    tiles = _ceil_div(problem.elements, config.block_elements)
    programs = _persistent_program_count(tiles, multiprocessor_count, config.persistent_waves)
    return LinearFlatBottomPlan(
        problem=problem,
        config=config,
        block_elements=config.block_elements,
        num_warps=config.num_warps,
        programs=programs,
    )


_cached_linear_flat_bottom_plan = lru_cache(maxsize=1024)(_resolve_linear_flat_bottom_plan)
