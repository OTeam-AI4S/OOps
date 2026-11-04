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

from oops.core import LaunchProfile, select_launch_config, validate_positive_parameters
from oops.core._math import _ceil_div, _next_power_of_two
from oops.runtime import CUDA_MAX_GRID_X, INT32_MAX


@dataclass(frozen=True, slots=True)
class IndexedGatherProblem:
    edges: int
    features: int
    dtype: torch.dtype

    def __post_init__(self) -> None:
        validate_positive_parameters(edges=self.edges, features=self.features)


@dataclass(frozen=True, slots=True)
class IndexedReductionProblem:
    size: int
    edges: int
    features: int
    dtype: torch.dtype

    def __post_init__(self) -> None:
        validate_positive_parameters(size=self.size, edges=self.edges, features=self.features)


@dataclass(frozen=True, slots=True)
class IndexedReductionConfig:
    tile_elements: int = 1024
    max_block_features: int = 64
    min_block_edges: int = 16
    max_block_edges: int = 64
    scan_steps: int = 4
    carry_block_carries: int = 128
    carry_block_features: int = 8
    radix_log_block: int = 8
    init_block_elements: int = 1024
    gather_wide_features: int = 128
    gather_narrow_features: int = 64

    def __post_init__(self) -> None:
        validate_positive_parameters(
            tile_elements=self.tile_elements,
            max_block_features=self.max_block_features,
            min_block_edges=self.min_block_edges,
            max_block_edges=self.max_block_edges,
            scan_steps=self.scan_steps,
            carry_block_carries=self.carry_block_carries,
            carry_block_features=self.carry_block_features,
            radix_log_block=self.radix_log_block,
            init_block_elements=self.init_block_elements,
            gather_wide_features=self.gather_wide_features,
            gather_narrow_features=self.gather_narrow_features,
        )


@dataclass(frozen=True, slots=True)
class IndexedReductionRule:
    config: IndexedReductionConfig
    min_features: int = 1
    min_edges: int = 1
    dtypes: tuple[torch.dtype, ...] | None = None

    def can_implement(self, problem: IndexedReductionProblem) -> bool:
        if self.dtypes is not None and problem.dtype not in self.dtypes:
            return False
        return problem.features >= self.min_features

    def is_preferred(self, problem: IndexedReductionProblem) -> bool:
        return self.can_implement(problem) and problem.edges >= self.min_edges


@dataclass(frozen=True, slots=True)
class IndexedGatherPlan:
    problem: IndexedGatherProblem
    config: IndexedReductionConfig
    block_rows: int
    block_features: int
    num_warps: int
    grid: tuple[int]
    index_int32: bool


@dataclass(frozen=True, slots=True)
class IndexedReductionPlan:
    problem: IndexedReductionProblem
    config: IndexedReductionConfig
    block_edges: int
    scan_steps: int
    chunk_edges: int
    block_features: int
    num_warps: int
    grid: tuple[int]
    carry_block_carries: int
    carry_block_features: int
    carry_warps: int
    carry_grid: tuple[int]
    radix_log_block: int
    init_block_elements: int
    init_warps: int
    key_int32: bool


@dataclass(frozen=True, slots=True)
class IndexedReductionSchedule:
    profile: LaunchProfile[IndexedReductionProblem, IndexedReductionConfig]

    def resolve(self, problem: IndexedReductionProblem, *, cache: bool = True) -> IndexedReductionPlan:
        config = select_launch_config(problem, self.profile)
        if not cache or torch.compiler.is_compiling():
            return _make_plan(problem, config)
        return _cached_plan(problem, config)

    def resolve_gather(self, problem: IndexedGatherProblem, *, cache: bool = True) -> IndexedGatherPlan:
        probe = IndexedReductionProblem(
            size=1,
            edges=problem.edges,
            features=problem.features,
            dtype=problem.dtype,
        )
        config = select_launch_config(probe, self.profile)
        if not cache or torch.compiler.is_compiling():
            return _make_gather_plan(problem, config)
        return _cached_gather_plan(problem, config)


@lru_cache(maxsize=1024)
def _cached_plan(problem: IndexedReductionProblem, config: IndexedReductionConfig) -> IndexedReductionPlan:
    return _make_plan(problem, config)


@lru_cache(maxsize=1024)
def _cached_gather_plan(problem: IndexedGatherProblem, config: IndexedReductionConfig) -> IndexedGatherPlan:
    return _make_gather_plan(problem, config)


def _make_gather_plan(problem: IndexedGatherProblem, config: IndexedReductionConfig) -> IndexedGatherPlan:
    if problem.features >= config.gather_wide_features and problem.dtype.itemsize >= 4:
        block_features = config.gather_wide_features
        block_rows = 8
    elif problem.features >= config.gather_narrow_features:
        block_features = config.gather_narrow_features
        block_rows = 8 if problem.dtype.itemsize <= 2 else 16
    else:
        block_features = _next_power_of_two(problem.features)
        block_rows = min(64, max(16, 512 // block_features))
    programs = _ceil_div(problem.edges, block_rows) * _ceil_div(problem.features, block_features)
    index_int32 = problem.edges < INT32_MAX and problem.features < INT32_MAX and programs <= INT32_MAX
    return IndexedGatherPlan(
        problem=problem,
        config=config,
        block_rows=block_rows,
        block_features=block_features,
        num_warps=4,
        grid=(min(programs, CUDA_MAX_GRID_X),),
        index_int32=index_int32,
    )


def _make_plan(problem: IndexedReductionProblem, config: IndexedReductionConfig) -> IndexedReductionPlan:
    double = problem.dtype == torch.float64
    key_int32 = problem.size < INT32_MAX
    max_features = max(16, config.max_block_features // 2) if double else config.max_block_features
    tile_budget = max(512, config.tile_elements // 2) if double else config.tile_elements
    block_features = min(max_features, _next_power_of_two(problem.features))
    block_edges = min(config.max_block_edges, max(config.min_block_edges, tile_budget // block_features))
    scan_steps = config.scan_steps
    chunk_edges = block_edges * scan_steps
    num_warps = 4 if block_edges * block_features >= 1024 else 2

    tiles = _ceil_div(problem.edges, chunk_edges)
    feature_tiles = _ceil_div(problem.features, block_features)

    num_carries = 2 * tiles
    carry_max_features = max(4, config.carry_block_features // 2) if double else config.carry_block_features
    carry_block_features = min(carry_max_features, _next_power_of_two(problem.features))
    carry_block_carries = config.carry_block_carries // 2 if double else config.carry_block_carries
    carry_tiles = _ceil_div(num_carries, carry_block_carries)
    carry_feature_tiles = _ceil_div(problem.features, carry_block_features)
    carry_warps = 4 if carry_block_carries * carry_block_features >= 512 else 2

    return IndexedReductionPlan(
        problem=problem,
        config=config,
        block_edges=block_edges,
        scan_steps=scan_steps,
        chunk_edges=chunk_edges,
        block_features=block_features,
        num_warps=num_warps,
        grid=(min(tiles * feature_tiles, CUDA_MAX_GRID_X),),
        carry_block_carries=carry_block_carries,
        carry_block_features=carry_block_features,
        carry_warps=carry_warps,
        carry_grid=(min(carry_tiles * carry_feature_tiles, CUDA_MAX_GRID_X),),
        radix_log_block=config.radix_log_block,
        init_block_elements=config.init_block_elements,
        init_warps=4,
        key_int32=key_int32,
    )
