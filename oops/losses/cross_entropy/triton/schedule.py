# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch

from oops.core import validate_positive_parameters
from oops.core.math import ceil_div, next_power_of_two, require_power_of_two
from oops.runtime import CUDA_MAX_GRID_X, INT32_MAX

DISTOGRAM_CLASS_BLOCK = 256
_WARP_ELEMENTS = 512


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
    backward_block_classes: int = 1024

    def __post_init__(self) -> None:
        require_power_of_two("cross-entropy block_rows", self.block_rows)
        require_power_of_two("cross-entropy block_classes", self.block_classes)
        require_power_of_two("cross-entropy max_block_elements", self.max_block_elements)
        require_power_of_two("cross-entropy backward_block_classes", self.backward_block_classes)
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
    def resolve(self, problem: CrossEntropyProblem, *, backward: bool = False) -> CrossEntropyPlan:
        plan = _make_cross_entropy_plan(problem, self.config, backward=backward)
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
        require_power_of_two("distogram block_rows", self.block_rows)
        if self.accumulate_num_warps not in (None, 1, 2, 4, 8):
            raise ValueError("distogram accumulate_num_warps must be one of 1, 2, 4, or 8")
        if self.preferred_block_rows is not None:
            require_power_of_two("distogram preferred_block_rows", self.preferred_block_rows)
        if self.max_block_elements is not None:
            require_power_of_two("distogram max_block_elements", self.max_block_elements)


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
        return _make_distogram_cross_entropy_plan(problem, self.config, backward=backward)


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
    *,
    backward: bool = False,
) -> CrossEntropyPlan:
    # Keep narrow unaligned rows within a warp to avoid shared-memory
    # exchanges. Grow the tile on wide vocabularies to limit serial merges
    # of small probability mass into a dominant class.
    unaligned = problem.num_classes % 16 != 0
    classes = next_power_of_two(problem.num_classes)
    preferred = _WARP_ELEMENTS if unaligned else 4096
    if backward:
        block_classes = min(classes, config.backward_block_classes, config.max_block_elements)
    else:
        block_classes = min(config.block_classes, classes, max(preferred, classes // 64))
    budget = min(config.max_block_elements, _WARP_ELEMENTS) if unaligned else config.max_block_elements
    block_rows = min(config.block_rows, max(1, budget // block_classes), next_power_of_two(problem.rows))
    if backward and block_classes >= config.backward_block_classes:
        block_rows = 1
        num_warps = 2 if unaligned else 4
    elif block_classes >= _WARP_ELEMENTS:
        block_rows = min(block_rows, max(1, 1024 // block_classes))
        num_warps = min(8, block_classes // _WARP_ELEMENTS)
    else:
        num_warps = 1 if unaligned else _reduction_num_warps(block_rows * block_classes)
    return CrossEntropyPlan(
        grid=(min(CUDA_MAX_GRID_X, ceil_div(problem.rows, block_rows)),),
        block_rows=block_rows,
        block_classes=block_classes,
        num_warps=num_warps,
    )


def _make_distogram_cross_entropy_plan(
    problem: DistogramCrossEntropyProblem,
    config: DistogramCrossEntropyConfig,
    *,
    backward: bool = False,
) -> DistogramCrossEntropyPlan:
    classes = next_power_of_two(problem.num_classes)
    block_classes = min(DISTOGRAM_CLASS_BLOCK, classes)
    block_rows = min(config.block_rows, config.preferred_block_rows or config.block_rows)
    num_warps = config.accumulate_num_warps
    if problem.num_classes % 16:
        budget = 1024 if not backward and block_classes <= 64 else _WARP_ELEMENTS
        block_rows = min(block_rows, budget // block_classes)
        num_warps = 1
    elif not backward:
        # The streaming forward can reduce several class tiles while processing
        # many more pairs per block. Backward also needs to write each class.
        block_classes = min(block_classes, max(32, classes // 4))
        block_rows = min(block_rows, 4096 // block_classes)
        num_warps = min(4, num_warps or 4)
    elif block_classes >= 256 or (problem.dtype is torch.float32 and block_classes >= 128):
        block_rows = min(block_rows, 2048 // block_classes)
        num_warps = 4
    if config.max_block_elements is not None:
        block_rows = min(block_rows, max(1, config.max_block_elements // block_classes))
    return DistogramCrossEntropyPlan(
        row_blocks=ceil_div(problem.rows_per_batch, block_rows),
        block_rows=block_rows,
        block_classes=block_classes,
        accumulate_num_warps=num_warps or _reduction_num_warps(block_rows * block_classes),
        wide_offsets=_distogram_needs_wide_offsets(problem, block_rows, block_classes),
    )


def _distogram_class_tail(classes: int, block: int) -> int:
    # Keep aligned and warp-width rows intact. A short, unaligned tail
    # otherwise nearly doubles the lanes of a single class tile.
    half = block // 2
    if half > 32 and classes % 16 and half < classes <= half + half // 16:
        return next_power_of_two(classes - half)
    return 0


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
