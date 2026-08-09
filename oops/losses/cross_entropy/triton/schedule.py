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

from dataclasses import dataclass, replace
from functools import lru_cache

import torch

from oops.core import validate_positive_parameters
from oops.core._math import _ceil_div, _next_power_of_two, _require_power_of_two
from oops.runtime import CUDA_MAX_GRID_X, INT32_MAX

DISTOGRAM_CLASS_BLOCK = 256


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


@dataclass(frozen=True, slots=True)
class DistogramCrossEntropyProblem:
    batch: int
    num_tokens: int
    num_classes: int
    dtype: torch.dtype | None = None

    def __post_init__(self) -> None:
        validate_positive_parameters(
            batch=self.batch,
            num_tokens=self.num_tokens,
            num_classes=self.num_classes,
        )

    @property
    def rows_per_batch(self) -> int:
        return self.num_tokens * self.num_tokens


@dataclass(frozen=True, slots=True)
class DistogramCrossEntropyConfig:
    block_rows: int = 128
    max_block_elements: int | None = None
    accumulate_num_warps: int | None = None
    preferred_block_rows: int | None = None

    def __post_init__(self) -> None:
        _require_power_of_two("distogram block_rows", self.block_rows)
        if self.accumulate_num_warps not in (None, 1, 2, 4, 8):
            raise ValueError("distogram accumulate_num_warps must be one of 1, 2, 4, or 8")
        if self.preferred_block_rows is not None:
            _require_power_of_two("distogram preferred_block_rows", self.preferred_block_rows)
        if self.max_block_elements is not None:
            _require_power_of_two("distogram max_block_elements", self.max_block_elements)


@dataclass(frozen=True, slots=True)
class DistogramCrossEntropyPlan:
    row_blocks: int
    block_rows: int
    block_classes: int
    accumulate_num_warps: int
    wide_offsets: bool


@dataclass(frozen=True, slots=True)
class DistogramCrossEntropySchedule:
    config: DistogramCrossEntropyConfig

    @lru_cache(maxsize=1024)  # noqa: B019 - module-owned immutable schedule
    def resolve(self, problem: DistogramCrossEntropyProblem, *, backward: bool = False) -> DistogramCrossEntropyPlan:
        plan = _make_distogram_cross_entropy_plan(problem, self.config)
        return _bounded_class_reduction_plan(problem, plan, backward=backward)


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


@dataclass(frozen=True, slots=True)
class DistogramCrossEntropyRule:
    config: DistogramCrossEntropySchedule
    min_tokens: int = 0
    min_classes: int = 0
    max_classes: int | None = None
    dtypes: tuple[torch.dtype, ...] | None = None

    def can_implement(self, problem: DistogramCrossEntropyProblem) -> bool:
        return self.dtypes is None or problem.dtype in self.dtypes

    def is_preferred(self, problem: DistogramCrossEntropyProblem) -> bool:
        return (
            self.can_implement(problem)
            and problem.num_tokens >= self.min_tokens
            and problem.num_classes >= self.min_classes
            and (self.max_classes is None or problem.num_classes <= self.max_classes)
        )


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


def _bounded_class_reduction_plan(
    problem: DistogramCrossEntropyProblem, plan: DistogramCrossEntropyPlan, *, backward: bool = False
) -> DistogramCrossEntropyPlan:
    half_wide_backward = (
        backward and problem.dtype in (torch.float16, torch.bfloat16) and 256 <= plan.block_classes <= 2048
    )
    if not half_wide_backward and (problem.dtype is not torch.float32 or plan.block_classes < 128):
        return plan
    rows = min(plan.block_rows, 2048 // plan.block_classes)
    return replace(plan, block_rows=rows, row_blocks=_ceil_div(problem.rows_per_batch, rows), accumulate_num_warps=4)


def _make_distogram_cross_entropy_plan(
    problem: DistogramCrossEntropyProblem,
    config: DistogramCrossEntropyConfig,
) -> DistogramCrossEntropyPlan:
    block_classes = min(DISTOGRAM_CLASS_BLOCK, _next_power_of_two(problem.num_classes))
    block_rows = min(config.block_rows, config.preferred_block_rows or config.block_rows)
    if config.max_block_elements is not None:
        block_rows = min(block_rows, max(1, config.max_block_elements // block_classes))
    return DistogramCrossEntropyPlan(
        row_blocks=_ceil_div(problem.rows_per_batch, block_rows),
        block_rows=block_rows,
        block_classes=block_classes,
        accumulate_num_warps=config.accumulate_num_warps or _reduction_num_warps(block_rows * block_classes),
        wide_offsets=_distogram_needs_wide_offsets(problem, block_rows, block_classes),
    )


def _distogram_needs_wide_offsets(
    problem: DistogramCrossEntropyProblem,
    block_rows: int,
    block_classes: int,
) -> bool:
    # Masked row padding is included in the address-width bound.
    padding_rows = block_rows - 1
    row_base = problem.batch * problem.rows_per_batch - 1 + padding_rows
    logits_offset = (
        problem.batch * problem.rows_per_batch * problem.num_classes
        - 1
        + padding_rows * problem.num_classes
        + ((-problem.num_classes) % block_classes)
    )
    token_mask_offset = problem.batch * problem.num_tokens - 1 + padding_rows
    return max(row_base, logits_offset, token_mask_offset, problem.batch * 2 - 1) > INT32_MAX


def _reduction_num_warps(block_size: int) -> int:
    if block_size >= 2048:
        return 8
    if block_size >= 512:
        return 4
    return 1
