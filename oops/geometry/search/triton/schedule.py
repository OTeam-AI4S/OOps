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
from oops.runtime.tiles import _require_num_warps

_DEFAULT_WORKSPACE_BYTES = 32 * 1024**2


@dataclass(frozen=True, slots=True)
class SearchProblem:
    rows: int
    size: int
    paths_per_row: int
    return_fit: bool = False
    single_mask_buffer: bool = False

    def __post_init__(self) -> None:
        validate_positive_parameters(
            rows=self.rows,
            size=self.size,
            paths_per_row=self.paths_per_row,
        )

    @property
    def total_paths(self) -> int:
        return self.rows * self.paths_per_row


@dataclass(frozen=True, slots=True)
class SearchConfig:
    block_positions: int = 128
    num_warps: int = 1
    prepare_block_positions: int = 512
    prepare_num_warps: int = 4
    finalize_block_items: int = 512
    finalize_num_warps: int = 4
    workspace_bytes: int = _DEFAULT_WORKSPACE_BYTES
    num_stages: int = 1

    def __post_init__(self) -> None:
        validate_positive_parameters(
            block_positions=self.block_positions,
            num_warps=self.num_warps,
            prepare_block_positions=self.prepare_block_positions,
            prepare_num_warps=self.prepare_num_warps,
            finalize_block_items=self.finalize_block_items,
            finalize_num_warps=self.finalize_num_warps,
            workspace_bytes=self.workspace_bytes,
            num_stages=self.num_stages,
        )
        if self.block_positions < 64:
            raise ValueError(f"search block_positions must be at least 64; got {self.block_positions}")
        if self.prepare_block_positions < 64:
            raise ValueError(f"search prepare_block_positions must be at least 64; got {self.prepare_block_positions}")
        if self.finalize_block_items < 64:
            raise ValueError(f"search finalize_block_items must be at least 64; got {self.finalize_block_items}")
        _require_power_of_two("search block_positions", self.block_positions)
        _require_power_of_two("search prepare_block_positions", self.prepare_block_positions)
        _require_power_of_two("search finalize_block_items", self.finalize_block_items)
        _require_num_warps("search num_warps", self.num_warps)
        _require_num_warps("search prepare_num_warps", self.prepare_num_warps)
        _require_num_warps("search finalize_num_warps", self.finalize_num_warps)


@dataclass(frozen=True, slots=True)
class SearchRule:
    config: SearchConfig
    min_size: int = 0
    max_size: int | None = None
    min_total_paths: int = 0
    max_total_paths: int | None = None
    return_fit: bool | None = None
    single_mask_buffer: bool | None = None

    def can_implement(self, problem: SearchProblem) -> bool:
        if self.return_fit is not None and problem.return_fit is not self.return_fit:
            return False
        if self.single_mask_buffer is not None and problem.single_mask_buffer is not self.single_mask_buffer:
            return False
        return self.min_size >= 0 and (self.max_size is None or self.max_size >= self.min_size)

    def is_preferred(self, problem: SearchProblem) -> bool:
        if not self.can_implement(problem):
            return False
        if problem.size < self.min_size:
            return False
        if self.max_size is not None and problem.size > self.max_size:
            return False
        if problem.total_paths < self.min_total_paths:
            return False
        return self.max_total_paths is None or problem.total_paths <= self.max_total_paths


@dataclass(frozen=True, slots=True)
class SearchPlan:
    problem: SearchProblem
    config: SearchConfig
    block_positions: int
    num_warps: int
    num_stages: int
    words: int
    path_wave: int
    row_wave: int
    prepare_block_positions: int
    prepare_warps: int
    finalize_block_items: int
    finalize_warps: int


SearchDeltas = tuple[
    TargetProfile[LaunchProfileDelta[SearchProblem, SearchConfig]],
    ...,
]


@dataclass(frozen=True, slots=True, eq=False)
class SearchSchedule:
    profile: LaunchProfile[SearchProblem, SearchConfig]
    target_deltas: SearchDeltas = ()

    def resolve(
        self,
        problem: SearchProblem,
        target: TargetDescriptor | None = None,
    ) -> SearchPlan:
        if not torch.compiler.is_compiling():
            return _cached_resolve(self, problem, target)
        return _resolve_plan(self, problem, target)


def _resolve_plan(
    schedule: SearchSchedule,
    problem: SearchProblem,
    target: TargetDescriptor | None,
) -> SearchPlan:
    config = select_launch_config(problem, schedule.profile, target=target, target_deltas=schedule.target_deltas)
    return _make_plan(problem, config)


def _make_plan(
    problem: SearchProblem,
    config: SearchConfig,
) -> SearchPlan:
    words = max(1, _ceil_div(problem.size, 32))
    if problem.single_mask_buffer:
        bytes_per_path = 4 * words
        capacity = max(1, config.workspace_bytes // bytes_per_path)
        path_wave = min(capacity, problem.total_paths)
        row_wave = problem.rows
    else:
        mask_bytes = 8 * words
        bytes_per_path = mask_bytes + (25 + 4 * words if problem.return_fit else 9)
        capacity = max(1, config.workspace_bytes // bytes_per_path)
        path_wave = min(capacity, problem.paths_per_row)
        row_wave = min(problem.rows, max(1, capacity // path_wave))

    return SearchPlan(
        problem=problem,
        config=config,
        block_positions=config.block_positions,
        num_warps=config.num_warps,
        num_stages=config.num_stages,
        words=words,
        path_wave=path_wave,
        row_wave=row_wave,
        prepare_block_positions=config.prepare_block_positions,
        prepare_warps=config.prepare_num_warps,
        finalize_block_items=config.finalize_block_items,
        finalize_warps=config.finalize_num_warps,
    )


_cached_resolve = lru_cache(maxsize=512)(_resolve_plan)
