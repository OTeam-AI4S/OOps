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
from oops.runtime import CUDA_MAX_GRID_X, is_compiling
from oops.runtime.tiles import _require_num_warps

MAX_FUSED_COUPLING_DIM = 16
MAX_STATIC_COUPLING_DIM = 9
SHARED_WEIGHTS_ATOMIC_SPLITS = 64


def _bucket_coupling_dim(dim: int) -> int:
    if dim <= 4:
        return 4
    if dim <= 8:
        return 8
    return 16


def _persistent_grid(total_tiles: int, multiprocessor_count: int, persistent_waves: int) -> tuple[int]:
    if total_tiles <= 0:
        return (1,)
    return (min(total_tiles, max(1, multiprocessor_count * persistent_waves), CUDA_MAX_GRID_X),)


@dataclass(frozen=True, slots=True)
class CouplingTensorProductProblem:
    batches: int
    left_channels: int
    right_channels: int
    output_channels: int
    left_dim: int
    right_dim: int
    output_dim: int
    shared_weights: bool = False


@dataclass(frozen=True, slots=True)
class CouplingTensorProductConfig:
    block_batches: int = 128
    block_left_channels: int = 64
    block_pairs: int = 32
    block_output_channels: int = 32
    num_warps: int = 4
    persistent_waves: int = 16

    def __post_init__(self) -> None:
        validate_positive_parameters(
            block_batches=self.block_batches,
            block_left_channels=self.block_left_channels,
            block_pairs=self.block_pairs,
            block_output_channels=self.block_output_channels,
            num_warps=self.num_warps,
            persistent_waves=self.persistent_waves,
        )
        for name in ("block_batches", "block_left_channels", "block_pairs", "block_output_channels"):
            _require_power_of_two(f"coupling tensor-product {name}", getattr(self, name))
        _require_num_warps("coupling tensor-product num_warps", self.num_warps)


@dataclass(frozen=True, slots=True)
class CouplingTensorProductRule:
    config: CouplingTensorProductConfig
    min_channels: int = 0
    require_shared_weights: bool = False
    max_output_channels: int | None = None

    def can_implement(self, problem: CouplingTensorProductProblem) -> bool:
        if self.require_shared_weights and not problem.shared_weights:
            return False
        if self.max_output_channels is not None and problem.output_channels > self.max_output_channels:
            return False
        return max(problem.left_channels, problem.right_channels) >= self.min_channels

    def is_preferred(self, problem: CouplingTensorProductProblem) -> bool:
        return self.can_implement(problem)


@dataclass(frozen=True, slots=True)
class CouplingTensorProductPlan:
    problem: CouplingTensorProductProblem
    config: CouplingTensorProductConfig
    input_precision: str
    grid: tuple[int]


@dataclass(frozen=True, slots=True)
class CouplingTensorProductSchedule:
    profile: LaunchProfile[CouplingTensorProductProblem, CouplingTensorProductConfig]
    multiprocessor_count: int = 128

    def select_config(self, problem: CouplingTensorProductProblem) -> CouplingTensorProductConfig:
        if is_compiling():
            return select_launch_config(problem, self.profile)
        return _select_cached_coupling_config(
            self.profile,
            problem.left_channels,
            problem.right_channels,
            problem.output_channels,
            problem.shared_weights,
        )

    def resolve(
        self,
        problem: CouplingTensorProductProblem,
        input_precision: str,
        total_tiles: int,
    ) -> CouplingTensorProductPlan:
        config = self.select_config(problem)
        grid = _persistent_grid(total_tiles, self.multiprocessor_count, config.persistent_waves)
        return CouplingTensorProductPlan(
            problem=problem,
            config=config,
            input_precision=input_precision,
            grid=grid,
        )


@lru_cache(maxsize=512)
def _select_cached_coupling_config(
    profile: LaunchProfile[CouplingTensorProductProblem, CouplingTensorProductConfig],
    left_channels: int,
    right_channels: int,
    output_channels: int,
    shared_weights: bool,
) -> CouplingTensorProductConfig:
    problem = CouplingTensorProductProblem(
        batches=1,
        left_channels=left_channels,
        right_channels=right_channels,
        output_channels=output_channels,
        left_dim=1,
        right_dim=1,
        output_dim=1,
        shared_weights=shared_weights,
    )
    return select_launch_config(problem, profile)
