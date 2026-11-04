# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch

from oops.core import LaunchProfile, select_launch_config, validate_positive_parameters
from oops.core.math import ceil_div, next_power_of_two
from oops.runtime import CUDA_MAX_GRID_X, INT32_MAX


@dataclass(frozen=True, slots=True)
class IndexedGatherProblem:
    edges: int
    features: int
    dtype: torch.dtype
    contiguous: bool = True

    def __post_init__(self) -> None:
        validate_positive_parameters(edges=self.edges, features=self.features)


@dataclass(frozen=True, slots=True)
class IndexedReductionProblem:
    size: int
    edges: int
    features: int
    dtype: torch.dtype
    contiguous: bool = True

    def __post_init__(self) -> None:
        validate_positive_parameters(size=self.size, edges=self.edges, features=self.features)


@dataclass(frozen=True, slots=True)
class IndexedReductionConfig:
    tile_elements: int = 1024
    max_block_features: int = 256
    min_block_edges: int = 1
    max_block_edges: int = 8
    chunk_edges: int = 64
    partial_features: int = 64
    radix_log_block: int = 8
    gather_wide_features: int = 256
    gather_tile_elements: int = 512
    num_warps: int = 2
    prepare_program_budget: int = 4096

    def __post_init__(self) -> None:
        validate_positive_parameters(
            tile_elements=self.tile_elements,
            max_block_features=self.max_block_features,
            min_block_edges=self.min_block_edges,
            max_block_edges=self.max_block_edges,
            chunk_edges=self.chunk_edges,
            partial_features=self.partial_features,
            radix_log_block=self.radix_log_block,
            gather_wide_features=self.gather_wide_features,
            gather_tile_elements=self.gather_tile_elements,
            num_warps=self.num_warps,
            prepare_program_budget=self.prepare_program_budget,
        )


@dataclass(frozen=True, slots=True)
class IndexedReductionRule:
    config: IndexedReductionConfig
    min_features: int = 1
    min_edges: int = 1
    dtypes: tuple[torch.dtype, ...] | None = None
    max_average_degree: int | None = None
    vectorized: bool = False

    def can_implement(self, problem: IndexedReductionProblem) -> bool:
        if self.dtypes is not None and problem.dtype not in self.dtypes:
            return False
        return problem.features >= self.min_features

    def is_preferred(self, problem: IndexedReductionProblem) -> bool:
        if self.vectorized and (not problem.contiguous or problem.features * problem.dtype.itemsize % 16):
            return False
        if self.max_average_degree is not None and problem.edges > self.max_average_degree * problem.size:
            return False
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
    block_rows: int
    chunk_edges: int
    block_features: int
    partial_features: int
    num_warps: int
    programs: int
    prepare_programs: int
    feature_groups: int
    radix_log_block: int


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
            contiguous=problem.contiguous,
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
    block_features = min(config.gather_wide_features, next_power_of_two(problem.features))
    block_rows = min(256, max(4, config.gather_tile_elements // block_features))
    programs = ceil_div(problem.edges, block_rows) * ceil_div(problem.features, block_features)
    index_int32 = (
        problem.edges <= INT32_MAX - block_rows
        and problem.features <= INT32_MAX - block_features
        and programs <= INT32_MAX // 2
    )
    return IndexedGatherPlan(
        problem=problem,
        config=config,
        block_rows=block_rows,
        block_features=block_features,
        num_warps=2,
        grid=(min(programs, CUDA_MAX_GRID_X),),
        index_int32=index_int32,
    )


def _make_plan(problem: IndexedReductionProblem, config: IndexedReductionConfig) -> IndexedReductionPlan:
    double = problem.dtype == torch.float64
    budget = config.tile_elements // (2 if double else 1)
    # Narrow rows can process more edges per tile. Keep the full-chunk
    # payload bounded while shrinking the buffer for long runs.
    width = next_power_of_two(problem.features)
    scale = min(4, max(1, 2 * config.max_block_features // width))
    chunk_edges = config.chunk_edges * scale
    partial_features = min(config.partial_features // scale, width)
    chunks = ceil_div(problem.edges, chunk_edges)

    average = ceil_div(problem.edges * scale, 4 * problem.size)
    block_edges = min(config.max_block_edges, max(config.min_block_edges, next_power_of_two(average)))
    block_features = min(config.max_block_features, width, budget // block_edges)
    # Amortize output stores over more rows when most destinations must
    # be empty. Keep the whole edge-feature tile within the register budget.
    rows_per_edge = next_power_of_two(ceil_div(problem.size, problem.edges))
    rows = min(64, max(1, 128 // block_features)) * min(8, rows_per_edge)
    # Cap output traffic per program as well as the reduction volume.
    # Unaligned rows use scalar loads and benefit less from packing.
    aligned = problem.features * problem.dtype.itemsize % 16 == 0
    output_budget = 2048 // problem.dtype.itemsize
    if not aligned:
        output_budget = min(output_budget, 512)
    block_rows = min(256 if aligned else 64, rows, min(output_budget, budget // block_edges) // block_features)
    # Limit idle feature tiles for chunks that contain several keys.
    feature_groups = min(ceil_div(problem.features, partial_features), ceil_div(config.prepare_program_budget, chunks))
    return IndexedReductionPlan(
        problem=problem,
        config=config,
        block_rows=block_rows,
        block_edges=block_edges,
        chunk_edges=chunk_edges,
        block_features=block_features,
        partial_features=partial_features,
        num_warps=config.num_warps,
        programs=ceil_div(problem.size, block_rows) * ceil_div(problem.features, block_features),
        prepare_programs=chunks * feature_groups,
        feature_groups=feature_groups,
        radix_log_block=config.radix_log_block,
    )
