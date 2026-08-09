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
from oops.runtime import CUDA_MAX_GRID_X


@dataclass(frozen=True, slots=True)
class CrossEntropyProblem:
    rows: int
    num_classes: int
    dtype: torch.dtype | None = None

    def __post_init__(self) -> None:
        validate_positive_parameters(rows=self.rows, num_classes=self.num_classes)


@dataclass(frozen=True, slots=True)
class CrossEntropyConfig:
    block_rows: int = 32
    block_classes: int = 4096
    max_block_elements: int = 8192

    def __post_init__(self) -> None:
        _require_power_of_two("cross-entropy block_rows", self.block_rows)
        _require_power_of_two("cross-entropy block_classes", self.block_classes)
        _require_power_of_two("cross-entropy max_block_elements", self.max_block_elements)
        if self.block_classes > self.max_block_elements:
            raise ValueError("cross-entropy class tile exceeds the block element budget")


@dataclass(frozen=True, slots=True)
class CrossEntropyPlan:
    grid: tuple[int]
    block_rows: int
    block_classes: int
    num_warps: int

    def grid_fits(self) -> bool:
        return (0 < self.grid[0]) & (self.grid[0] <= CUDA_MAX_GRID_X)


@dataclass(frozen=True, slots=True)
class CrossEntropySchedule:
    config: CrossEntropyConfig

    @lru_cache(maxsize=1024)  # noqa: B019 - module-owned immutable schedule
    def resolve(self, problem: CrossEntropyProblem) -> CrossEntropyPlan:
        plan = _make_cross_entropy_plan(problem, self.config)
        if not plan.grid_fits():
            raise ValueError("cross entropy has no launchable plan")
        return plan

    def supports(self, problem: CrossEntropyProblem) -> bool:
        return (problem.rows > 0) & (problem.num_classes > 0)


def _make_cross_entropy_plan(
    problem: CrossEntropyProblem,
    config: CrossEntropyConfig,
) -> CrossEntropyPlan:
    block_classes = min(config.block_classes, _next_power_of_two(problem.num_classes))
    block_rows = min(config.block_rows, config.max_block_elements // block_classes, _next_power_of_two(problem.rows))
    return CrossEntropyPlan(
        grid=(min(CUDA_MAX_GRID_X, _ceil_div(problem.rows, block_rows)),),
        block_rows=block_rows,
        block_classes=block_classes,
        num_warps=_reduction_num_warps(block_rows * block_classes),
    )


def _next_power_of_two(value: int) -> int:
    return 1 << (value - 1).bit_length()


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _require_power_of_two(name: str, value: int) -> None:
    if value <= 0 or value & (value - 1):
        raise ValueError(f"{name} must be a positive power of two; got {value}")


__all__ = [
    "CrossEntropyConfig",
    "CrossEntropyPlan",
    "CrossEntropyProblem",
    "CrossEntropySchedule",
]


@dataclass(frozen=True, slots=True)
class CrossEntropyRule:
    config: CrossEntropySchedule
    min_rows: int = 0
    min_classes: int = 0
    max_classes: int | None = None
    dtypes: tuple[torch.dtype, ...] | None = None

    def can_implement(self, problem: CrossEntropyProblem) -> bool:
        return self.config.supports(problem) and (self.dtypes is None or problem.dtype in self.dtypes)

    def is_preferred(self, problem: CrossEntropyProblem) -> bool:
        return (
            self.can_implement(problem)
            and problem.rows >= self.min_rows
            and problem.num_classes >= self.min_classes
            and (self.max_classes is None or problem.num_classes <= self.max_classes)
        )


def _reduction_num_warps(block_size: int) -> int:
    if block_size >= 2048:
        return 8
    if block_size >= 512:
        return 4
    return 1
