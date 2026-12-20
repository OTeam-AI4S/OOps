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
class InstructionTensorProductProblem:
    batches: int
    num_tiles: int
    max_output_channels: int
    max_reduction: int
    shared_weights: bool = False


@dataclass(frozen=True, slots=True)
class InstructionTensorProductConfig:
    block_out: int = 32
    block_k: int = 32
    block_dim: int = 16
    num_warps: int = 4
    persistent_waves: int = 16

    def __post_init__(self) -> None:
        validate_positive_parameters(
            block_out=self.block_out,
            block_k=self.block_k,
            block_dim=self.block_dim,
            num_warps=self.num_warps,
            persistent_waves=self.persistent_waves,
        )
        for name in ("block_out", "block_k", "block_dim"):
            _require_power_of_two(f"instruction tensor-product {name}", getattr(self, name))
        _require_num_warps("instruction tensor-product num_warps", self.num_warps)


@dataclass(frozen=True, slots=True)
class InstructionTensorProductRule:
    config: InstructionTensorProductConfig
    max_output_channels: int | None = None
    max_reduction: int | None = None
    min_reduction: int = 0
    require_shared_weights: bool = False

    def can_implement(self, problem: InstructionTensorProductProblem) -> bool:
        if self.require_shared_weights and not problem.shared_weights:
            return False
        return True

    def is_preferred(self, problem: InstructionTensorProductProblem) -> bool:
        if not self.can_implement(problem):
            return False
        if self.max_output_channels is not None and problem.max_output_channels > self.max_output_channels:
            return False
        if self.max_reduction is not None and problem.max_reduction > self.max_reduction:
            return False
        if problem.max_reduction < self.min_reduction:
            return False
        return True


@dataclass(frozen=True, slots=True)
class InstructionTensorProductLaunch:
    problem: InstructionTensorProductProblem
    config: InstructionTensorProductConfig
    input_precision: str
    grid: tuple[int]


@dataclass(frozen=True, slots=True)
class InstructionTensorProductSchedule:
    profile: LaunchProfile[InstructionTensorProductProblem, InstructionTensorProductConfig]
    multiprocessor_count: int = 128

    def select_config(self, problem: InstructionTensorProductProblem) -> InstructionTensorProductConfig:
        if is_compiling():
            return select_launch_config(problem, self.profile)
        return _select_cached_instruction_config(
            self.profile,
            problem.max_output_channels,
            problem.max_reduction,
            problem.shared_weights,
        )

    def resolve(
        self,
        problem: InstructionTensorProductProblem,
        input_precision: str,
    ) -> InstructionTensorProductLaunch:
        config = self.select_config(problem)
        grid = _persistent_grid(
            problem.batches * problem.num_tiles,
            self.multiprocessor_count,
            config.persistent_waves,
        )
        return InstructionTensorProductLaunch(
            problem=problem,
            config=config,
            input_precision=input_precision,
            grid=grid,
        )


@lru_cache(maxsize=256)
def _select_cached_instruction_config(
    profile: LaunchProfile[InstructionTensorProductProblem, InstructionTensorProductConfig],
    max_output_channels: int,
    max_reduction: int,
    shared_weights: bool,
) -> InstructionTensorProductConfig:
    problem = InstructionTensorProductProblem(
        batches=1,
        num_tiles=1,
        max_output_channels=max_output_channels,
        max_reduction=max_reduction,
        shared_weights=shared_weights,
    )
    return select_launch_config(problem, profile)
