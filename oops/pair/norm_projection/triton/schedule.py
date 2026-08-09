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
from enum import Enum
from functools import lru_cache
from typing import Generic, TypeVar

import torch
from triton.language import TRITON_MAX_TENSOR_NUMEL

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
from oops.core._math import _ceil_div, _next_power_of_two
from oops.runtime import COMPENSATED_FLOAT32_DOTS, CUDA_MAX_GRID_YZ, MIN_DOT_BLOCK
from oops.runtime.cuda import feature_grid
from oops.runtime.tiles import _require_dot_block

_ConfigT = TypeVar("_ConfigT")

_MAX_PARTIAL_SPLITS = 1024
_PARAMETER_WORKSPACE_BYTES = 256 << 20


class NormProjectionPhase(Enum):
    FORWARD = "forward"
    INPUT_BACKWARD = "input_backward"
    PARAMETER_BACKWARD = "parameter_backward"
    PARAMETER_REDUCTION = "parameter_reduction"


@dataclass(frozen=True, slots=True)
class NormProjectionProblem:
    num_rows: int
    pair_channels: int
    projection_channels: int
    projection_dtype: torch.dtype
    input_precision: str

    def __post_init__(self) -> None:
        validate_positive_parameters(
            num_rows=self.num_rows,
            pair_channels=self.pair_channels,
            projection_channels=self.projection_channels,
        )


@dataclass(frozen=True, slots=True)
class RowConfig:
    block_rows: int
    num_warps: int
    num_stages: int
    block_pair_channels: int = 128
    block_projection_channels: int = 32

    def __post_init__(self) -> None:
        validate_positive_parameters(
            block_rows=self.block_rows,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
        )
        _require_dot_block("block_rows", self.block_rows)
        _require_dot_block("block_pair_channels", self.block_pair_channels)
        _require_dot_block("block_projection_channels", self.block_projection_channels)


@dataclass(frozen=True, slots=True)
class ParameterBackwardConfig:
    block_rows: int
    block_channels: int
    num_warps: int
    num_stages: int
    block_projection_channels: int = 32

    def __post_init__(self) -> None:
        validate_positive_parameters(
            block_rows=self.block_rows,
            block_channels=self.block_channels,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
        )
        _require_dot_block("block_rows", self.block_rows)
        _require_dot_block("block_channels", self.block_channels)
        _require_dot_block("block_projection_channels", self.block_projection_channels)


@dataclass(frozen=True, slots=True)
class ParameterReductionConfig:

    block_columns: int
    block_splits: int
    num_warps: int
    num_stages: int

    def __post_init__(self) -> None:
        validate_positive_parameters(
            block_columns=self.block_columns,
            block_splits=self.block_splits,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
        )
        _require_dot_block("block_columns", self.block_columns)
        _require_dot_block("block_splits", self.block_splits)


@dataclass(frozen=True, slots=True)
class ParameterReductionPlan:
    grid: tuple[int]
    block_columns: int
    block_splits: int
    num_warps: int
    num_stages: int

    def grid_fits(self) -> bool:
        return _grid_fits(self.grid)


@dataclass(frozen=True, slots=True)
class NormProjectionRule(Generic[_ConfigT]):
    config: _ConfigT
    min_rows: int = 0
    projection_dtypes: tuple[torch.dtype, ...] | None = None
    min_pair_channels: int = 0
    max_pair_channels: int | None = None
    max_projection_channels: int | None = None

    def can_implement(self, problem: NormProjectionProblem) -> bool:
        return self.projection_dtypes is None or problem.projection_dtype in self.projection_dtypes

    def is_preferred(self, problem: NormProjectionProblem) -> bool:
        return (
            self.can_implement(problem)
            and problem.num_rows >= self.min_rows
            and problem.pair_channels >= self.min_pair_channels
            and (self.max_pair_channels is None or problem.pair_channels <= self.max_pair_channels)
            and (self.max_projection_channels is None or problem.projection_channels <= self.max_projection_channels)
        )


@dataclass(frozen=True, slots=True)
class NormProjectionPhaseProfile(Generic[_ConfigT]):
    generic: LaunchProfile[NormProjectionProblem, _ConfigT]
    target_deltas: tuple[TargetProfile[LaunchProfileDelta[NormProjectionProblem, _ConfigT]], ...] = ()

    def select(self, problem: NormProjectionProblem, target: TargetDescriptor | None) -> _ConfigT:
        return select_launch_config(problem, self.generic, target=target, target_deltas=self.target_deltas)

    def candidates(self, problem: NormProjectionProblem) -> tuple[_ConfigT, ...]:
        return select_launch_candidates(
            problem,
            self.generic,
            target_deltas=self.target_deltas,
        )

    def target_changes_plan(self, problem: NormProjectionProblem) -> bool:
        return target_delta_changes_config(problem, self.generic, self.target_deltas)


@dataclass(frozen=True, slots=True)
class RowPlan:
    grid: tuple[int, ...]
    block_rows: int
    block_pair_channels: int
    block_projection_channels: int
    num_warps: int
    num_stages: int
    input_precision: str

    def grid_fits(self) -> bool:
        return _grid_fits(self.grid)


@dataclass(frozen=True, slots=True)
class ParameterBackwardPlan:
    grid: tuple[int, int, int]
    num_splits: int
    block_rows: int
    block_pair_channels: int
    block_projection_channels: int
    num_warps: int
    affine_num_warps: int
    num_stages: int
    input_precision: str

    def grid_fits(self) -> bool:
        return _grid_fits(self.grid)


@dataclass(frozen=True, slots=True, eq=False)
class NormProjectionScheduleCatalog:
    forward: NormProjectionPhaseProfile[RowConfig]
    input_backward: NormProjectionPhaseProfile[RowConfig]
    parameter_backward: NormProjectionPhaseProfile[ParameterBackwardConfig]
    parameter_reduction: NormProjectionPhaseProfile[ParameterReductionConfig]

    def resolve_parameter_reduction(
        self,
        problem: NormProjectionProblem,
        *,
        target: TargetDescriptor | None = None,
    ) -> ParameterReductionPlan:
        if not torch.compiler.is_compiling():
            return _cached_resolve_parameter_reduction(self, problem, target)
        return _resolve_parameter_reduction(self, problem, target)

    def resolve_row(
        self,
        problem: NormProjectionProblem,
        phase: NormProjectionPhase,
        *,
        target: TargetDescriptor | None = None,
    ) -> RowPlan:
        if not torch.compiler.is_compiling():
            return _cached_resolve_row(self, problem, phase, target)
        return _resolve_row(self, problem, phase, target)

    def resolve_parameter_backward(
        self,
        problem: NormProjectionProblem,
        *,
        target: TargetDescriptor | None = None,
    ) -> ParameterBackwardPlan:
        if not torch.compiler.is_compiling():
            return _cached_resolve_parameter_backward(self, problem, target)
        return _resolve_parameter_backward(self, problem, target)

    def supports(self, problem: NormProjectionProblem, *, cache: bool = True) -> bool:
        if cache and not torch.compiler.is_compiling():
            return _cached_supports(self, problem)
        return _supports(self, problem)

    def target_changes_plan(
        self,
        problem: NormProjectionProblem,
        phases: tuple[NormProjectionPhase, ...],
    ) -> bool:
        if not torch.compiler.is_compiling():
            return _cached_target_changes_plan(self, problem, phases)
        return _target_changes_plan(self, problem, phases)

    def _profile(
        self,
        phase: NormProjectionPhase,
    ) -> (
        NormProjectionPhaseProfile[RowConfig]
        | NormProjectionPhaseProfile[ParameterBackwardConfig]
        | NormProjectionPhaseProfile[ParameterReductionConfig]
    ):
        if phase is NormProjectionPhase.FORWARD:
            return self.forward
        if phase is NormProjectionPhase.INPUT_BACKWARD:
            return self.input_backward
        if phase is NormProjectionPhase.PARAMETER_BACKWARD:
            return self.parameter_backward
        if phase is NormProjectionPhase.PARAMETER_REDUCTION:
            return self.parameter_reduction
        raise ValueError(f"unknown norm-projection phase: {phase}")

    def _row_profile(self, phase: NormProjectionPhase) -> NormProjectionPhaseProfile[RowConfig]:
        if phase is NormProjectionPhase.FORWARD:
            return self.forward
        if phase is NormProjectionPhase.INPUT_BACKWARD:
            return self.input_backward
        raise ValueError(f"{phase.value} is not a norm-projection row phase")


def _resolve_row(
    catalog: NormProjectionScheduleCatalog,
    problem: NormProjectionProblem,
    phase: NormProjectionPhase,
    target: TargetDescriptor | None,
) -> RowPlan:
    plan = _make_row_plan(problem, catalog._row_profile(phase).select(problem, target), phase)
    if plan is None or not plan.grid_fits():
        raise ValueError(f"norm projection has no launchable {phase.value} plan")
    return plan


@lru_cache(maxsize=1024)
def _cached_resolve_row(
    catalog: NormProjectionScheduleCatalog,
    problem: NormProjectionProblem,
    phase: NormProjectionPhase,
    target: TargetDescriptor | None,
) -> RowPlan:
    return _resolve_row(catalog, problem, phase, target)


def _resolve_parameter_backward(
    catalog: NormProjectionScheduleCatalog,
    problem: NormProjectionProblem,
    target: TargetDescriptor | None,
) -> ParameterBackwardPlan:
    plan = _make_parameter_backward_plan(problem, catalog.parameter_backward.select(problem, target))
    if plan is None or not plan.grid_fits():
        raise ValueError("norm projection has no launchable parameter-backward plan")
    return plan


@lru_cache(maxsize=1024)
def _cached_resolve_parameter_backward(
    catalog: NormProjectionScheduleCatalog,
    problem: NormProjectionProblem,
    target: TargetDescriptor | None,
) -> ParameterBackwardPlan:
    return _resolve_parameter_backward(catalog, problem, target)


def _make_parameter_reduction_plan(
    problem: NormProjectionProblem,
    config: ParameterReductionConfig,
) -> ParameterReductionPlan:
    width = (problem.projection_channels + 2) * problem.pair_channels
    return ParameterReductionPlan(
        grid=(_ceil_div(width, config.block_columns),),
        block_columns=config.block_columns,
        block_splits=config.block_splits,
        num_warps=config.num_warps,
        num_stages=config.num_stages,
    )


def _resolve_parameter_reduction(
    catalog: NormProjectionScheduleCatalog,
    problem: NormProjectionProblem,
    target: TargetDescriptor | None,
) -> ParameterReductionPlan:
    plan = _make_parameter_reduction_plan(problem, catalog.parameter_reduction.select(problem, target))
    if not plan.grid_fits():
        raise ValueError("norm projection has no launchable parameter-reduction plan")
    return plan


@lru_cache(maxsize=1024)
def _cached_resolve_parameter_reduction(
    catalog: NormProjectionScheduleCatalog,
    problem: NormProjectionProblem,
    target: TargetDescriptor | None,
) -> ParameterReductionPlan:
    return _resolve_parameter_reduction(catalog, problem, target)


def _supports(catalog: NormProjectionScheduleCatalog, problem: NormProjectionProblem) -> bool:
    for forward_config in catalog.forward.candidates(problem):
        forward_plan = _make_row_plan(problem, forward_config, NormProjectionPhase.FORWARD)
        if forward_plan is None or not forward_plan.grid_fits():
            return False
    for input_config in catalog.input_backward.candidates(problem):
        input_plan = _make_row_plan(problem, input_config, NormProjectionPhase.INPUT_BACKWARD)
        if input_plan is None or not input_plan.grid_fits():
            return False
    for parameter_config in catalog.parameter_backward.candidates(problem):
        parameter_plan = _make_parameter_backward_plan(problem, parameter_config)
        if parameter_plan is None or not parameter_plan.grid_fits():
            return False
    return all(
        _make_parameter_reduction_plan(problem, reduction_config).grid_fits()
        for reduction_config in catalog.parameter_reduction.candidates(problem)
    )


@lru_cache(maxsize=1024)
def _cached_supports(catalog: NormProjectionScheduleCatalog, problem: NormProjectionProblem) -> bool:
    return _supports(catalog, problem)


def _target_changes_plan(
    catalog: NormProjectionScheduleCatalog,
    problem: NormProjectionProblem,
    phases: tuple[NormProjectionPhase, ...],
) -> bool:
    return any(catalog._profile(phase).target_changes_plan(problem) for phase in phases)


@lru_cache(maxsize=1024)
def _cached_target_changes_plan(
    catalog: NormProjectionScheduleCatalog,
    problem: NormProjectionProblem,
    phases: tuple[NormProjectionPhase, ...],
) -> bool:
    return _target_changes_plan(catalog, problem, phases)


def _make_row_plan(
    problem: NormProjectionProblem,
    config: RowConfig,
    phase: NormProjectionPhase,
) -> RowPlan | None:
    forward = phase is NormProjectionPhase.FORWARD
    pair_limit = 2 * config.block_pair_channels if forward else config.block_pair_channels
    projection_limit = 2 * config.block_projection_channels if forward else config.block_projection_channels
    block_pair_channels = _channel_block(problem.pair_channels, pair_limit)
    block_projection_channels = _channel_block(problem.projection_channels, projection_limit)
    if not _projection_tile_fits(config.block_rows, block_pair_channels, block_projection_channels):
        return None
    num_stages = config.num_stages
    if forward:
        operand_bytes = (
            (config.block_rows + block_projection_channels) * block_pair_channels * problem.projection_dtype.itemsize
        )
        num_stages = min(num_stages, max(1, (64 << 10) // operand_bytes))
    rows = _ceil_div(problem.num_rows, config.block_rows)
    grid = (
        feature_grid(rows, _ceil_div(problem.projection_channels, block_projection_channels))
        if phase is NormProjectionPhase.FORWARD
        else (rows,)
    )
    return RowPlan(
        grid=grid,
        block_rows=config.block_rows,
        block_pair_channels=block_pair_channels,
        block_projection_channels=block_projection_channels,
        num_warps=config.num_warps,
        num_stages=num_stages,
        input_precision=problem.input_precision,
    )


def _make_parameter_backward_plan(
    problem: NormProjectionProblem,
    config: ParameterBackwardConfig,
) -> ParameterBackwardPlan | None:
    block_projection_channels = _channel_block(problem.projection_channels, config.block_projection_channels)
    if not _projection_tile_fits(config.block_rows, config.block_channels, block_projection_channels):
        return None
    partial_bytes = (problem.projection_channels + 2) * problem.pair_channels * torch.float32.itemsize
    max_splits = max(1, _PARAMETER_WORKSPACE_BYTES // partial_bytes)
    num_splits = min(_MAX_PARTIAL_SPLITS, max_splits, max(1, _ceil_div(problem.num_rows, config.block_rows)))
    return ParameterBackwardPlan(
        grid=feature_grid(
            num_splits,
            _ceil_div(problem.pair_channels, config.block_channels)
            * _ceil_div(problem.projection_channels, block_projection_channels),
        ),
        num_splits=num_splits,
        block_rows=config.block_rows,
        block_pair_channels=config.block_channels,
        block_projection_channels=block_projection_channels,
        num_warps=config.num_warps,
        affine_num_warps=(
            max(config.num_warps, _ceil_div(config.block_rows * config.block_channels, 1024))
            if problem.input_precision in COMPENSATED_FLOAT32_DOTS
            else config.num_warps
        ),
        num_stages=config.num_stages,
        input_precision=problem.input_precision,
    )


def _projection_tile_fits(rows: int, channels: int, heads: int) -> bool:
    return max(rows * channels, rows * heads, channels * heads) <= TRITON_MAX_TENSOR_NUMEL


def _channel_block(channels: int, limit: int) -> int:
    return min(limit, max(MIN_DOT_BLOCK, _next_power_of_two(channels)))


def _grid_fits(grid: tuple[int, ...]) -> bool:
    fits = grid[0] > 0
    for extent in grid[1:]:
        fits = fits & (0 < extent) & (extent <= CUDA_MAX_GRID_YZ)
    return fits
