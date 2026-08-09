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

from oops.core import validate_positive_parameters
from oops.core._math import _ceil_div, _require_power_of_two
from oops.runtime import CUDA_MAX_GRID_X
from oops.runtime.cuda import feature_grid
from oops.runtime.tiles import _require_num_warps


@dataclass(frozen=True, slots=True)
class SmoothLddtDenseProblem:
    batch: int
    atoms: int
    dtype: torch.dtype | None = None

    def __post_init__(self) -> None:
        validate_positive_parameters(batch=self.batch, atoms=self.atoms)


@dataclass(frozen=True, slots=True)
class SmoothLddtDenseConfig:
    block_pairs: int = 128
    row_block_atoms: int = 128
    num_warps: int = 4
    finalize_block_items: int = 256

    def __post_init__(self) -> None:
        _require_power_of_two("smooth-LDDT dense block_pairs", self.block_pairs)
        _require_power_of_two("smooth-LDDT dense row_block_atoms", self.row_block_atoms)
        _require_power_of_two("smooth-LDDT dense finalize_block_items", self.finalize_block_items)
        _require_num_warps("smooth-LDDT dense num_warps", self.num_warps)


@dataclass(frozen=True, slots=True)
class SmoothLddtDensePlan:
    problem: SmoothLddtDenseProblem
    config: SmoothLddtDenseConfig
    pairs_per_batch: int
    accumulate_grid: tuple[int, int, int]
    backward_grid: tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class SmoothLddtDenseSchedule:
    config: SmoothLddtDenseConfig

    @lru_cache(maxsize=1024)  # noqa: B019 - module-owned immutable schedule
    def resolve(self, problem: SmoothLddtDenseProblem) -> SmoothLddtDensePlan:
        return _make_smooth_lddt_dense_plan(problem, self.config)


def _make_smooth_lddt_dense_plan(
    problem: SmoothLddtDenseProblem,
    config: SmoothLddtDenseConfig,
) -> SmoothLddtDensePlan:
    pairs_per_batch = problem.atoms * problem.atoms
    return SmoothLddtDensePlan(
        problem=problem,
        config=config,
        pairs_per_batch=pairs_per_batch,
        accumulate_grid=feature_grid(_ceil_div(pairs_per_batch, config.block_pairs), problem.batch),
        backward_grid=feature_grid(problem.atoms, problem.batch),
    )


def _grid_1d_fits(grid: tuple[int]) -> bool:
    return (0 < grid[0]) & (grid[0] <= CUDA_MAX_GRID_X)


def _grid_2d_fits(grid: tuple[int, int]) -> bool:
    return _grid_1d_fits((grid[0],)) & (0 < grid[1]) & (grid[1] <= CUDA_MAX_GRID_YZ)


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _dense_finalize_num_warps(block_size: int) -> int:
    if block_size >= 256:
        return 4
    if block_size >= 64:
        return 2
    return 1


def _require_power_of_two(name: str, value: int) -> None:
    if value <= 0 or value & (value - 1):
        raise ValueError(f"{name} must be a positive power of two; got {value}")


__all__ = [
    "SmoothLddtDenseConfig",
    "SmoothLddtDensePlan",
    "SmoothLddtDenseProblem",
    "SmoothLddtDenseSchedule",
]


@dataclass(frozen=True, slots=True)
class SmoothLddtDenseRule:
    config: SmoothLddtDenseSchedule
    min_atoms: int = 0
    dtypes: tuple[torch.dtype, ...] | None = None

    def can_implement(self, problem: SmoothLddtDenseProblem) -> bool:
        return self.dtypes is None or problem.dtype in self.dtypes

    def is_preferred(self, problem: SmoothLddtDenseProblem) -> bool:
        return self.can_implement(problem) and problem.atoms >= self.min_atoms
