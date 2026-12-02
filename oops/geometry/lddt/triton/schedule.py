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

import math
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

_SUPPORTED_DTYPES = (torch.float32, torch.float64)
_DEFAULT_MULTIPROCESSORS = 80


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
    programs_per_multiprocessor: int = 4
    max_active_tiles: int = 262_144
    bounds_num_warps: int = 1
    mark_num_warps: int = 2
    count_num_warps: int = 2

    def __post_init__(self) -> None:
        _require_power_of_two("inter_residue_lddt_counts block_atoms", self.block_atoms)
        _require_power_of_two("inter_residue_lddt_counts block_frames", self.block_frames)
        if self.block_atoms < 16 or (self.block_atoms * self.block_atoms) % 32 != 0:
            raise ValueError("inter_residue_lddt_counts block_atoms^2 must be a multiple of 32 with block_atoms >= 16")
        validate_positive_parameters(
            programs_per_multiprocessor=self.programs_per_multiprocessor,
            max_active_tiles=self.max_active_tiles,
        )
        _require_num_warps("inter_residue_lddt_counts bounds_num_warps", self.bounds_num_warps)
        _require_num_warps("inter_residue_lddt_counts mark_num_warps", self.mark_num_warps)
        _require_num_warps("inter_residue_lddt_counts count_num_warps", self.count_num_warps)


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
    tile_capacity: int
    block_frames: int
    frame_blocks: int
    multiprocessors: int

    def count_grid(self, tiles: int) -> tuple[int, int]:
        r"""Return an SM-aligned 2D persistent consumer grid ``(tile_programs, frame_programs)``."""
        if self.frame_blocks <= 0 or tiles <= 0:
            return (1, 1)
        program_budget = self.config.programs_per_multiprocessor * self.multiprocessors
        if tiles < self.multiprocessors:
            tile_programs = max(1, tiles)
            frame_programs = min(self.frame_blocks, max(1, program_budget // tile_programs))
            return (tile_programs, frame_programs)
        waves = min(self.config.programs_per_multiprocessor, max(1, tiles // self.multiprocessors))
        aligned_programs = waves * self.multiprocessors
        frame_programs = math.gcd(aligned_programs, self.frame_blocks)
        tile_programs = aligned_programs // frame_programs
        return (tile_programs, frame_programs)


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
    return _make_plan(problem, config, target)


def _make_plan(
    problem: InterResidueLddtProblem,
    config: InterResidueLddtConfig,
    target: TargetDescriptor | None,
) -> InterResidueLddtPlan:
    atom_blocks = _ceil_div(problem.num_atoms, config.block_atoms)
    num_tiles = atom_blocks * (atom_blocks + 1) // 2
    has_frames = problem.num_frames > 0
    tile_capacity = min(num_tiles, config.max_active_tiles) if has_frames else max(1, num_tiles)
    block_frames = config.block_frames
    frame_blocks = _ceil_div(problem.num_frames, block_frames) if has_frames else 0
    multiprocessors = (
        target.resources.multiprocessor_count
        if target is not None and target.resources.multiprocessor_count is not None
        else _DEFAULT_MULTIPROCESSORS
    )
    return InterResidueLddtPlan(
        problem=problem,
        config=config,
        atom_blocks=atom_blocks,
        num_tiles=num_tiles,
        tile_capacity=tile_capacity,
        block_frames=block_frames,
        frame_blocks=frame_blocks,
        multiprocessors=multiprocessors,
    )


_cached_resolve = lru_cache(maxsize=512)(_resolve_plan)
