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

from oops.core import LaunchProfile, select_launch_config, validate_positive_parameters
from oops.core._math import _require_power_of_two
from oops.runtime import is_compiling
from oops.runtime.tiles import _require_num_warps

from .coupling_schedule import _persistent_grid


@dataclass(frozen=True, slots=True)
class TensorProductPlanProblem:
    batches: int
    num_tiles: int
    max_dim: int
    has_dense_mode: bool = False
    shared_weights: bool = False


@dataclass(frozen=True, slots=True)
class TensorProductPlanConfig:
    block_channels: int = 64
    block_pairs: int = 32
    block_output_channels: int = 32
    num_warps: int = 4
    persistent_waves: int = 16

    def __post_init__(self) -> None:
        validate_positive_parameters(
            block_channels=self.block_channels,
            block_pairs=self.block_pairs,
            block_output_channels=self.block_output_channels,
            num_warps=self.num_warps,
            persistent_waves=self.persistent_waves,
        )
        for name in ("block_channels", "block_pairs", "block_output_channels"):
            _require_power_of_two(f"tensor-product plan {name}", getattr(self, name))
        _require_num_warps("tensor-product plan num_warps", self.num_warps)


@dataclass(frozen=True, slots=True)
class TensorProductPlanRule:
    config: TensorProductPlanConfig
    require_dense_mode: bool = False
    require_shared_weights: bool = False

    def can_implement(self, problem: TensorProductPlanProblem) -> bool:
        if self.require_dense_mode and not problem.has_dense_mode:
            return False
        if self.require_shared_weights and not problem.shared_weights:
            return False
        return True

    def is_preferred(self, problem: TensorProductPlanProblem) -> bool:
        return self.can_implement(problem)


@dataclass(frozen=True, slots=True)
class TensorProductPlanLaunch:
    problem: TensorProductPlanProblem
    config: TensorProductPlanConfig
    input_precision: str
    grid: tuple[int]


@dataclass(frozen=True, slots=True)
class TensorProductPlanSchedule:
    profile: LaunchProfile[TensorProductPlanProblem, TensorProductPlanConfig]
    multiprocessor_count: int = 128

    def select_config(self, problem: TensorProductPlanProblem) -> TensorProductPlanConfig:
        if is_compiling():
            return select_launch_config(problem, self.profile)
        return _select_cached_plan_config(
            self.profile,
            problem.has_dense_mode,
            problem.shared_weights,
        )

    def resolve(
        self,
        problem: TensorProductPlanProblem,
        input_precision: str,
    ) -> TensorProductPlanLaunch:
        config = self.select_config(problem)
        grid = _persistent_grid(
            problem.batches * problem.num_tiles,
            self.multiprocessor_count,
            config.persistent_waves,
        )
        return TensorProductPlanLaunch(
            problem=problem,
            config=config,
            input_precision=input_precision,
            grid=grid,
        )


@lru_cache(maxsize=128)
def _select_cached_plan_config(
    profile: LaunchProfile[TensorProductPlanProblem, TensorProductPlanConfig],
    has_dense_mode: bool,
    shared_weights: bool,
) -> TensorProductPlanConfig:
    problem = TensorProductPlanProblem(
        batches=1,
        num_tiles=1,
        max_dim=1,
        has_dense_mode=has_dense_mode,
        shared_weights=shared_weights,
    )
    return select_launch_config(problem, profile)
