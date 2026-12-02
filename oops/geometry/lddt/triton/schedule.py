# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch

from oops.core import LaunchProfile, LaunchProfileDelta, TargetDescriptor, TargetProfile, select_launch_config
from oops.core.math import ceil_div, require_power_of_two
from oops.runtime import CUDA_MAX_GRID_YZ
from oops.runtime.tiles import require_num_warps

_SUPPORTED_DTYPES = (torch.float32, torch.float64)


@dataclass(frozen=True, slots=True)
class InterResidueLddtProblem:
    num_atoms: int
    num_frames: int
    work_dtype: torch.dtype

    def __post_init__(self) -> None:
        if self.num_atoms < 0:
            raise ValueError("inter_residue_lddt_counts num_atoms must be non-negative")
        if self.num_frames < 0:
            raise ValueError("inter_residue_lddt_counts num_frames must be non-negative")
        if self.work_dtype not in _SUPPORTED_DTYPES:
            raise ValueError("inter_residue_lddt_counts work_dtype must be float32 or float64")


@dataclass(frozen=True, slots=True)
class InterResidueLddtConfig:
    block_atoms: int = 16
    block_frames: int = 16
    group_columns: int = 1
    bounds_num_warps: int = 1
    count_num_warps: int = 2

    def __post_init__(self) -> None:
        require_power_of_two("inter_residue_lddt_counts block_atoms", self.block_atoms)
        require_power_of_two("inter_residue_lddt_counts block_frames", self.block_frames)
        require_power_of_two("inter_residue_lddt_counts group_columns", self.group_columns)
        if self.block_atoms < 16:
            raise ValueError("inter_residue_lddt_counts block_atoms must be at least 16")
        require_num_warps("inter_residue_lddt_counts bounds_num_warps", self.bounds_num_warps)
        require_num_warps("inter_residue_lddt_counts count_num_warps", self.count_num_warps)


@dataclass(frozen=True, slots=True)
class LddtCountsRule:
    config: InterResidueLddtConfig
    dtypes: tuple[torch.dtype, ...] | None = None
    min_atoms: int = 0
    max_atoms: int | None = None
    min_frames: int = 0
    max_frames: int | None = None

    def can_implement(self, problem: InterResidueLddtProblem) -> bool:
        return self.dtypes is None or problem.work_dtype in self.dtypes

    def is_preferred(self, problem: InterResidueLddtProblem) -> bool:
        return (
            self.can_implement(problem)
            and problem.num_atoms >= self.min_atoms
            and (self.max_atoms is None or problem.num_atoms <= self.max_atoms)
            and problem.num_frames >= self.min_frames
            and (self.max_frames is None or problem.num_frames <= self.max_frames)
        )


InterResidueLddtRule = LddtCountsRule


@dataclass(frozen=True, slots=True)
class InterResidueLddtPlan:
    problem: InterResidueLddtProblem
    config: InterResidueLddtConfig
    atom_blocks: int
    num_tiles: int
    frame_programs: int


InterResidueLddtDeltas = tuple[
    TargetProfile[LaunchProfileDelta[InterResidueLddtProblem, InterResidueLddtConfig]],
    ...,
]


@dataclass(frozen=True, slots=True, eq=False)
class InterResidueLddtSchedule:
    profile: LaunchProfile[InterResidueLddtProblem, InterResidueLddtConfig]
    target_deltas: InterResidueLddtDeltas = ()

    def resolve(
        self,
        problem: InterResidueLddtProblem,
        *,
        target: TargetDescriptor | None = None,
    ) -> InterResidueLddtPlan:
        if not torch.compiler.is_compiling():
            return _cached_resolve(self, problem, target)
        return _resolve_plan(self, problem, target)


def _resolve_plan(
    schedule: InterResidueLddtSchedule,
    problem: InterResidueLddtProblem,
    target: TargetDescriptor | None,
) -> InterResidueLddtPlan:
    config = select_launch_config(problem, schedule.profile, target=target, target_deltas=schedule.target_deltas)
    atom_blocks = ceil_div(problem.num_atoms, config.block_atoms)
    groups = ceil_div(atom_blocks, config.group_columns)
    num_tiles = groups * (groups + 1) // 2 * config.group_columns
    # Program zero also counts reference contacts when there are no predictions.
    frame_programs = max(1, min(CUDA_MAX_GRID_YZ, ceil_div(problem.num_frames, config.block_frames)))
    return InterResidueLddtPlan(
        problem=problem,
        config=config,
        atom_blocks=atom_blocks,
        num_tiles=num_tiles,
        frame_programs=frame_programs,
    )


_cached_resolve = lru_cache(maxsize=512)(_resolve_plan)
