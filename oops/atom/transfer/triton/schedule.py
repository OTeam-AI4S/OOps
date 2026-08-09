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
from typing import Literal

import torch

from oops.core import (
    LaunchProfile,
    LaunchProfileDelta,
    TargetDescriptor,
    TargetProfile,
    select_launch_candidates,
    select_launch_config,
    target_delta_changes_config,
    validate_positive_parameters,
)
from oops.core._math import _ceil_div, _next_power_of_two, _require_power_of_two
from oops.runtime import HALF_DTYPES
from oops.runtime.cuda import MAX_FEATURE_TILES, _grid_3d_fits, feature_grid
from oops.runtime.tiles import _require_num_warps

AtomToTokenReductionKind = Literal["regular", "sorted"]


_MASK_PLAN_KIND = {
    "regular": 0,
    "sorted": 2,
}


@dataclass(frozen=True, slots=True)
class AtomToTokenReductionProblem:
    batch: int
    atoms: int
    num_tokens: int
    channels: int
    dtype: torch.dtype
    kind: AtomToTokenReductionKind
    width: int
    has_atom_mask: bool
    mask_batch_repeat: int

    def __post_init__(self) -> None:
        validate_positive_parameters(
            batch=self.batch,
            atoms=self.atoms,
            num_tokens=self.num_tokens,
            channels=self.channels,
            width=self.width,
            mask_batch_repeat=self.mask_batch_repeat,
        )
        if self.kind not in _MASK_PLAN_KIND:
            raise ValueError(f"unknown atom-to-token mean kind: {self.kind}")
        if self.batch % self.mask_batch_repeat:
            raise ValueError("mask_batch_repeat must divide the flattened batch")


@dataclass(frozen=True, slots=True)
class AtomToTokenReductionConfig:
    block_channels: int = 64
    block_atoms: int = 64
    num_warps: int = 2

    def __post_init__(self) -> None:
        _require_power_of_two("atom-to-token block_channels", self.block_channels)
        _require_power_of_two("atom-to-token block_atoms", self.block_atoms)
        if self.block_atoms * self.block_channels > 1 << 20:
            raise ValueError("atom-to-token tile exceeds Triton's block-tensor element limit")
        _require_num_warps("atom-to-token num_warps", self.num_warps)


@dataclass(frozen=True, slots=True)
class AtomToTokenReductionPlan:
    problem: AtomToTokenReductionProblem
    segment_grid: tuple[int, int, int]
    flat_output_shape: tuple[int, int, int]
    flat_atom_shape: tuple[int, int, int]
    block_channels: int
    block_atoms: int
    num_warps: int
    max_iters: int
    accumulate_fp32: bool
    mask_plan_kind: int

    def grid_fits(self) -> bool:
        return _segment_grid_fits(self.segment_grid)


@dataclass(frozen=True, slots=True)
class AtomToTokenReductionSchedule:
    config: AtomToTokenReductionConfig

    def resolve(self, problem: AtomToTokenReductionProblem) -> AtomToTokenReductionPlan:
        if not torch.compiler.is_compiling():
            return _cached_atom_to_token_reduce_plan(self, problem)
        return _resolve_atom_to_token_reduce_plan(self, problem)

    def supports(self, problem: AtomToTokenReductionProblem) -> bool:
        return _domain_fits(problem) & (problem.channels <= MAX_FEATURE_TILES * self.config.block_channels)

    def supports_layout(
        self,
        kind: AtomToTokenReductionKind,
        *,
        atoms: int,
        num_tokens: int,
        width: int,
    ) -> bool:
        return _layout_fits(kind, atoms=atoms, num_tokens=num_tokens, width=width)


@dataclass(frozen=True, slots=True)
class BatchedAtomToTokenReductionProblem:
    r"""``mapping_batch_repeat`` is S when the mapping omits the final sample axis, otherwise one."""

    batch: int
    mapping_batch: int
    mapping_batch_repeat: int
    atoms: int
    num_tokens: int
    channels: int
    dtype: torch.dtype
    has_atom_mask: bool
    mask_batch_repeat: int

    def __post_init__(self) -> None:
        validate_positive_parameters(
            batch=self.batch,
            mapping_batch=self.mapping_batch,
            mapping_batch_repeat=self.mapping_batch_repeat,
            atoms=self.atoms,
            num_tokens=self.num_tokens,
            channels=self.channels,
            mask_batch_repeat=self.mask_batch_repeat,
        )
        if self.mapping_batch * self.mapping_batch_repeat != self.batch:
            raise ValueError("mapping_batch_repeat must expand mapping_batch exactly to batch")
        if self.batch % self.mask_batch_repeat:
            raise ValueError("mask_batch_repeat must divide the flattened batch")


@dataclass(frozen=True, slots=True)
class BatchedAtomToTokenReductionConfig:
    block_channels: int = 64
    block_atoms: int = 64
    mask_vjp_block_atoms: int = 16
    num_warps: int = 2

    def __post_init__(self) -> None:
        for name, value in (
            ("batched atom-to-token block_channels", self.block_channels),
            ("batched atom-to-token block_atoms", self.block_atoms),
            ("batched atom-to-token mask_vjp_block_atoms", self.mask_vjp_block_atoms),
        ):
            _require_power_of_two(name, value)
        if max(self.block_atoms, self.mask_vjp_block_atoms) * self.block_channels > 1 << 20:
            raise ValueError("batched atom-to-token tile exceeds Triton's block-tensor element limit")
        _require_num_warps("batched atom-to-token num_warps", self.num_warps)


@dataclass(frozen=True, slots=True)
class BatchedAtomToTokenReductionPlan:
    problem: BatchedAtomToTokenReductionProblem
    segment_grid: tuple[int, int, int]
    flat_atom_shape: tuple[int, int, int]
    flat_output_shape: tuple[int, int, int]
    block_channels: int
    block_atoms: int
    mask_vjp_block_atoms: int
    num_warps: int

    def grid_fits(self) -> bool:
        return _segment_grid_fits(self.segment_grid)


@dataclass(frozen=True, slots=True)
class BatchedAtomToTokenReductionSchedule:

    generic: LaunchProfile[BatchedAtomToTokenReductionProblem, BatchedAtomToTokenReductionConfig]
    target_deltas: tuple[
        TargetProfile[LaunchProfileDelta[BatchedAtomToTokenReductionProblem, BatchedAtomToTokenReductionConfig]],
        ...,
    ] = ()

    def resolve(
        self,
        problem: BatchedAtomToTokenReductionProblem,
        *,
        target: TargetDescriptor | None = None,
    ) -> BatchedAtomToTokenReductionPlan:
        config = select_launch_config(problem, self.generic, target=target, target_deltas=self.target_deltas)
        plan = _make_atom_to_token_reduce_batched_plan(problem, config)
        if not plan.grid_fits():
            raise ValueError("batched atom-to-token mean has no launchable plan")
        return plan

    def supports(self, problem: BatchedAtomToTokenReductionProblem) -> bool:
        return all(
            _make_atom_to_token_reduce_batched_plan(problem, config).grid_fits()
            for config in select_launch_candidates(
                problem,
                self.generic,
                target_deltas=self.target_deltas,
            )
        )

    def target_changes_plan(self, problem: BatchedAtomToTokenReductionProblem) -> bool:
        return target_delta_changes_config(problem, self.generic, self.target_deltas)


@dataclass(frozen=True, slots=True)
class NestedAtomToTokenReductionProblem:
    total_atoms: int
    total_tokens: int
    sample_size: int
    channels: int
    dtype: torch.dtype
    has_atom_mask: bool


@dataclass(frozen=True, slots=True)
class NestedAtomToTokenReductionConfig:

    block_channels: int = 64
    block_atoms: int = 64
    max_block_segments: int = 128
    mask_block_atoms: int = 16
    num_warps: int = 2

    def __post_init__(self) -> None:
        for name, value in (
            ("nested atom-to-token block_channels", self.block_channels),
            ("nested atom-to-token block_atoms", self.block_atoms),
            ("nested atom-to-token max_block_segments", self.max_block_segments),
            ("nested atom-to-token mask_block_atoms", self.mask_block_atoms),
        ):
            _require_power_of_two(name, value)
        if self.block_atoms * self.block_channels > 1 << 20:
            raise ValueError("nested atom-to-token reduction tile exceeds Triton's block-tensor element limit")
        _require_num_warps("nested atom-to-token num_warps", self.num_warps)


@dataclass(frozen=True, slots=True)
class NestedAtomToTokenReductionPlan:
    problem: NestedAtomToTokenReductionProblem
    segment_rows: int
    segment_tiles: int
    feature_tiles: int
    block_channels: int
    block_atoms: int
    block_segments: int
    mask_block_atoms: int
    num_warps: int


@dataclass(frozen=True, slots=True)
class NestedAtomToTokenReductionSchedule:

    generic: LaunchProfile[NestedAtomToTokenReductionProblem, NestedAtomToTokenReductionConfig]
    target_deltas: tuple[
        TargetProfile[LaunchProfileDelta[NestedAtomToTokenReductionProblem, NestedAtomToTokenReductionConfig]],
        ...,
    ] = ()

    def resolve(
        self,
        problem: NestedAtomToTokenReductionProblem,
        *,
        target: TargetDescriptor | None = None,
    ) -> NestedAtomToTokenReductionPlan:
        config = select_launch_config(problem, self.generic, target=target, target_deltas=self.target_deltas)
        return _make_atom_to_token_reduce_nested_plan(problem, config)

    def target_changes_plan(self, problem: NestedAtomToTokenReductionProblem) -> bool:
        return target_delta_changes_config(problem, self.generic, self.target_deltas)


def _segment_grid_fits(grid: tuple[int, int, int]) -> bool:
    rows, tiles, planes = grid
    return (rows > 0) & _grid_3d_fits((1, tiles, planes))


def _resolve_atom_to_token_reduce_plan(
    schedule: AtomToTokenReductionSchedule,
    problem: AtomToTokenReductionProblem,
) -> AtomToTokenReductionPlan:
    config = schedule.config
    if not _domain_fits(problem):
        raise ValueError("atom-to-token mean has no launchable plan")
    plan = _make_plan(problem, config)
    if not plan.grid_fits():
        raise ValueError("atom-to-token mean has no launchable plan")
    return plan


@lru_cache(maxsize=1024)
def _cached_atom_to_token_reduce_plan(
    schedule: AtomToTokenReductionSchedule,
    problem: AtomToTokenReductionProblem,
) -> AtomToTokenReductionPlan:
    return _resolve_atom_to_token_reduce_plan(schedule, problem)


def _make_plan(
    problem: AtomToTokenReductionProblem,
    config: AtomToTokenReductionConfig,
) -> AtomToTokenReductionPlan:
    segment_grid = feature_grid(
        problem.batch * problem.num_tokens,
        _ceil_div(problem.channels, config.block_channels),
    )
    return AtomToTokenReductionPlan(
        problem=problem,
        segment_grid=segment_grid,
        flat_output_shape=(problem.batch, problem.num_tokens, problem.channels),
        flat_atom_shape=(problem.batch, problem.atoms, problem.channels),
        block_channels=_launch_channel_block(problem.channels, config.block_channels),
        block_atoms=min(config.block_atoms, _next_power_of_two(problem.width)),
        num_warps=config.num_warps,
        max_iters=max(1, problem.atoms.bit_length()),
        accumulate_fp32=problem.dtype in HALF_DTYPES,
        mask_plan_kind=_MASK_PLAN_KIND[problem.kind],
    )


def _make_atom_to_token_reduce_nested_plan(
    problem: NestedAtomToTokenReductionProblem,
    config: NestedAtomToTokenReductionConfig,
) -> NestedAtomToTokenReductionPlan:
    segment_rows = problem.total_tokens * problem.sample_size
    block_segments = min(
        config.max_block_segments,
        _next_power_of_two(_ceil_div(problem.total_tokens, max(problem.total_atoms, 1))),
    )
    return NestedAtomToTokenReductionPlan(
        problem=problem,
        segment_rows=segment_rows,
        segment_tiles=_ceil_div(segment_rows, block_segments),
        feature_tiles=_ceil_div(problem.channels, config.block_channels),
        block_channels=_launch_channel_block(problem.channels, config.block_channels),
        block_atoms=config.block_atoms,
        block_segments=block_segments,
        mask_block_atoms=config.mask_block_atoms,
        num_warps=config.num_warps,
    )


def _make_atom_to_token_reduce_batched_plan(
    problem: BatchedAtomToTokenReductionProblem,
    config: BatchedAtomToTokenReductionConfig,
) -> BatchedAtomToTokenReductionPlan:
    return BatchedAtomToTokenReductionPlan(
        problem=problem,
        segment_grid=feature_grid(
            problem.batch * problem.num_tokens,
            _ceil_div(problem.channels, config.block_channels),
        ),
        flat_atom_shape=(problem.batch, problem.atoms, problem.channels),
        flat_output_shape=(problem.batch, problem.num_tokens, problem.channels),
        block_channels=_launch_channel_block(problem.channels, config.block_channels),
        block_atoms=min(config.block_atoms, _next_power_of_two(_ceil_div(problem.atoms, problem.num_tokens))),
        mask_vjp_block_atoms=config.mask_vjp_block_atoms,
        num_warps=config.num_warps,
    )


def _domain_fits(problem: AtomToTokenReductionProblem) -> bool:
    return _layout_fits(
        problem.kind,
        atoms=problem.atoms,
        num_tokens=problem.num_tokens,
        width=problem.width,
    )


def _layout_fits(
    kind: AtomToTokenReductionKind,
    *,
    atoms: int,
    num_tokens: int,
    width: int,
) -> bool:
    if kind == "regular":
        return (atoms == num_tokens * width) & (width > 0)
    return width > 0


def _launch_channel_block(channels: int, capacity: int) -> int:
    if torch.compiler.is_compiling() or isinstance(channels, torch.SymInt):
        return capacity
    return min(capacity, _next_power_of_two(channels))
