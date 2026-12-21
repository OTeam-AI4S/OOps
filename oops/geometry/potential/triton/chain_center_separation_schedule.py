# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch
import triton

from oops.core import (
    LaunchProfile,
    LaunchProfileDelta,
    TargetDescriptor,
    TargetProfile,
    select_launch_config,
    validate_positive_parameters,
)
from oops.core.math import ceil_div

from .schedule import _persistent_program_count


@dataclass(frozen=True, slots=True)
class ChainCenterSeparationProblem:
    batches: int
    num_atoms: int
    storage_chains: int
    num_pairs: int
    energy_rows: int
    dtype: torch.dtype

    def __post_init__(self) -> None:
        validate_positive_parameters(
            storage_chains=self.storage_chains,
            num_pairs=self.num_pairs,
            energy_rows=self.energy_rows,
        )
        if self.batches < 0 or self.num_atoms < 0:
            raise ValueError("chain_center_separation batches and num_atoms must be nonnegative")


@dataclass(frozen=True, slots=True)
class ChainCenterSeparationConfig:
    block_atoms: int
    block_scatter: int
    max_block_pairs: int
    atom_warps: int
    scatter_warps: int
    persistent_waves: int

    def __post_init__(self) -> None:
        validate_positive_parameters(
            block_atoms=self.block_atoms,
            block_scatter=self.block_scatter,
            max_block_pairs=self.max_block_pairs,
            atom_warps=self.atom_warps,
            scatter_warps=self.scatter_warps,
            persistent_waves=self.persistent_waves,
        )


@dataclass(frozen=True, slots=True)
class ChainCenterSeparationRule:
    config: ChainCenterSeparationConfig
    min_batch_atoms: int = 0
    dtypes: tuple[torch.dtype, ...] | None = None

    def can_implement(self, problem: ChainCenterSeparationProblem) -> bool:
        return self.dtypes is None or problem.dtype in self.dtypes

    def is_preferred(self, problem: ChainCenterSeparationProblem) -> bool:
        return self.can_implement(problem) and (problem.batches * problem.num_atoms) >= self.min_batch_atoms


@dataclass(frozen=True, slots=True)
class ChainCenterSeparationPlan:
    problem: ChainCenterSeparationProblem
    config: ChainCenterSeparationConfig
    block_pairs: int
    pair_warps: int
    atom_tiles: int
    scatter_tiles: int
    pair_shards: int
    backward_programs: int


@dataclass(frozen=True, slots=True, eq=False)
class ChainCenterSeparationSchedule:
    generic: LaunchProfile[ChainCenterSeparationProblem, ChainCenterSeparationConfig]
    target_deltas: tuple[
        TargetProfile[LaunchProfileDelta[ChainCenterSeparationProblem, ChainCenterSeparationConfig]],
        ...,
    ] = ()

    def resolve(
        self,
        problem: ChainCenterSeparationProblem,
        *,
        target: TargetDescriptor | None = None,
    ) -> ChainCenterSeparationPlan:
        if not torch.compiler.is_compiling():
            return _cached_chain_center_separation_plan(self, problem, target)
        return _resolve_chain_center_separation_plan(self, problem, target)


def _make_chain_center_separation_plan(
    problem: ChainCenterSeparationProblem,
    config: ChainCenterSeparationConfig,
    multiprocessor_count: int,
) -> ChainCenterSeparationPlan:
    block_pairs = min(triton.next_power_of_2(max(problem.num_pairs, 16)), config.max_block_pairs)
    pair_warps = max(1, min(block_pairs // 32, 8))
    atom_tiles = ceil_div(problem.num_atoms, config.block_atoms) if problem.num_atoms > 0 else 0
    scatter_tiles = ceil_div(problem.num_atoms, config.block_scatter) if problem.num_atoms > 0 else 0
    # Use spare programs for independent pair tiles, keeping the energy
    # reduction workspace bounded by the persistent launch budget.
    budget = multiprocessor_count * config.persistent_waves
    pair_shards = min(ceil_div(problem.num_pairs, block_pairs), max(1, budget // problem.energy_rows))
    backward_programs = _persistent_program_count(
        problem.energy_rows * pair_shards, multiprocessor_count, config.persistent_waves
    )
    return ChainCenterSeparationPlan(
        problem=problem,
        config=config,
        block_pairs=block_pairs,
        pair_warps=pair_warps,
        atom_tiles=atom_tiles,
        scatter_tiles=scatter_tiles,
        pair_shards=pair_shards,
        backward_programs=backward_programs,
    )


def _resolve_chain_center_separation_plan(
    schedule: ChainCenterSeparationSchedule,
    problem: ChainCenterSeparationProblem,
    target: TargetDescriptor | None,
) -> ChainCenterSeparationPlan:
    config = select_launch_config(problem, schedule.generic, target=target, target_deltas=schedule.target_deltas)
    multiprocessor_count = (target.resources.multiprocessor_count if target is not None else None) or 128
    return _make_chain_center_separation_plan(problem, config, multiprocessor_count)


_cached_chain_center_separation_plan = lru_cache(maxsize=1024)(_resolve_chain_center_separation_plan)
