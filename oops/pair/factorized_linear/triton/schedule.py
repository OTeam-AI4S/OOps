# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Generic, TypeVar

import torch

from oops.core import (
    LaunchProfile,
    LaunchProfileDelta,
    TargetDescriptor,
    TargetProfile,
    select_launch_candidates,
    select_launch_config,
    validate_positive_parameters,
)
from oops.core.math import ceil_div, next_power_of_two, require_power_of_two
from oops.runtime import MIN_DOT_BLOCK, halved_dot_blocks, narrowed_dot_tile
from oops.runtime.cuda import MAX_FEATURE_TILES, feature_grid, grid_3d_fits
from oops.runtime.tiles import require_dot_block

_ConfigT = TypeVar("_ConfigT")

_MAX_WEIGHT_SPLITS = 256
_WEIGHT_WORKSPACE_BYTES = 128 << 20


@dataclass(frozen=True, slots=True)
class FactorizedLinearProblem:
    batch_size: int
    tokens: int
    pair_channels: int
    token_channels: int
    output_channels: int
    dtype: torch.dtype
    input_precision: str

    def __post_init__(self) -> None:
        validate_positive_parameters(
            batch_size=self.batch_size,
            tokens=self.tokens,
            output_channels=self.output_channels,
        )


@dataclass(frozen=True, slots=True)
class FactorizedLinearConfig:
    block_rows: int
    block_channels: int
    block_reduction: int
    num_warps: int
    num_stages: int

    def __post_init__(self) -> None:
        validate_positive_parameters(
            block_rows=self.block_rows,
            block_channels=self.block_channels,
            block_reduction=self.block_reduction,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
        )
        require_dot_block("block_rows", self.block_rows)
        require_dot_block("block_channels", self.block_channels)
        require_dot_block("block_reduction", self.block_reduction)


@dataclass(frozen=True, slots=True)
class TokenReductionConfig:
    block_channels: int
    block_reduction: int
    num_warps: int
    num_stages: int

    def __post_init__(self) -> None:
        validate_positive_parameters(
            block_channels=self.block_channels,
            block_reduction=self.block_reduction,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
        )
        require_dot_block("block_channels", self.block_channels)
        require_dot_block("block_reduction", self.block_reduction)


@dataclass(frozen=True, slots=True)
class BiasReductionConfig:
    block_rows: int
    block_channels: int
    max_splits: int
    num_warps: int
    num_stages: int = 1

    def __post_init__(self) -> None:
        validate_positive_parameters(
            block_rows=self.block_rows,
            block_channels=self.block_channels,
            max_splits=self.max_splits,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
        )
        require_power_of_two("block_rows", self.block_rows)
        require_dot_block("block_channels", self.block_channels)


@dataclass(frozen=True, slots=True)
class PartialReductionConfig:
    block_columns: int
    block_splits: int
    num_warps: int
    num_stages: int = 1

    def __post_init__(self) -> None:
        validate_positive_parameters(
            block_columns=self.block_columns,
            block_splits=self.block_splits,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
        )
        require_dot_block("block_columns", self.block_columns)
        require_dot_block("block_splits", self.block_splits)


def _channels_aligned(problem: FactorizedLinearProblem | SegmentedFactorizedLinearProblem, alignment: int) -> bool:
    return (
        problem.pair_channels % alignment == 0
        and problem.token_channels % alignment == 0
        and problem.output_channels % alignment == 0
    )


@dataclass(frozen=True, slots=True)
class FactorizedLinearRule(Generic[_ConfigT]):

    config: _ConfigT
    min_rows: int = 0
    max_rows: int | None = None
    min_channels: int = 0
    max_channels: int | None = None
    dtypes: tuple[torch.dtype, ...] | None = None
    min_pair_channels: int = 0
    max_pair_channels: int | None = None
    unaligned_output_row_bytes: int | None = None
    channel_alignment: int = 1

    def can_implement(self, problem: FactorizedLinearProblem) -> bool:
        block_channels = getattr(self.config, "block_channels", MIN_DOT_BLOCK)
        return (
            problem.pair_channels >= self.min_pair_channels
            and _channels_aligned(problem, self.channel_alignment)
            and (self.max_pair_channels is None or problem.pair_channels <= self.max_pair_channels)
            and problem.output_channels >= self.min_channels
            and (self.max_channels is None or problem.output_channels <= self.max_channels)
            and (self.dtypes is None or problem.dtype in self.dtypes)
            and (
                self.unaligned_output_row_bytes is None
                or (
                    (problem.output_channels * problem.dtype.itemsize) % self.unaligned_output_row_bytes != 0
                    and ceil_div(problem.output_channels, block_channels) <= MAX_FEATURE_TILES
                )
            )
        )

    def is_preferred(self, problem: FactorizedLinearProblem) -> bool:
        rows = problem.batch_size * problem.tokens * problem.tokens
        return (
            self.can_implement(problem) and rows >= self.min_rows and (self.max_rows is None or rows <= self.max_rows)
        )


@dataclass(frozen=True, slots=True)
class FactorizedLinearPhaseProfile(Generic[_ConfigT]):
    generic: LaunchProfile[FactorizedLinearProblem, _ConfigT]
    target_deltas: tuple[TargetProfile[LaunchProfileDelta[FactorizedLinearProblem, _ConfigT]], ...] = ()

    def select(self, problem: FactorizedLinearProblem, target: TargetDescriptor | None) -> _ConfigT:
        return select_launch_config(problem, self.generic, target=target, target_deltas=self.target_deltas)

    def candidates(self, problem: FactorizedLinearProblem) -> tuple[_ConfigT, ...]:
        return select_launch_candidates(problem, self.generic, target_deltas=self.target_deltas)


@dataclass(frozen=True, slots=True)
class FactorizedLinearPlan:
    grid: tuple[int, int, int]
    block_rows: int
    block_channels: int
    block_reduction: int
    num_warps: int
    num_stages: int
    input_precision: str

    def grid_fits(self) -> bool:
        return _projection_grid_fits(self.grid)


@dataclass(frozen=True, slots=True)
class WeightBackwardPlan:
    tiles: int
    num_splits: int
    block_channels: int
    block_inputs: int
    block_reduction: int
    num_warps: int
    num_stages: int
    input_precision: str


@dataclass(frozen=True, slots=True)
class FactorizedLinearScheduleCatalog:
    pair_projection: FactorizedLinearPhaseProfile[FactorizedLinearConfig]
    token_projection: FactorizedLinearPhaseProfile[FactorizedLinearConfig]
    token_reduction: FactorizedLinearPhaseProfile[TokenReductionConfig]
    backward_gemm: FactorizedLinearPhaseProfile[FactorizedLinearConfig]
    weight_backward: FactorizedLinearPhaseProfile[FactorizedLinearConfig]
    bias_reduction: FactorizedLinearPhaseProfile[BiasReductionConfig]
    partial_reduction: FactorizedLinearPhaseProfile[PartialReductionConfig]

    def resolve_pair_projection(
        self,
        problem: FactorizedLinearProblem,
        shared_memory_bytes: int,
        *,
        target: TargetDescriptor | None = None,
    ) -> FactorizedLinearPlan:
        plan = _make_pair_projection_plan(
            problem,
            self.pair_projection.select(problem, target),
            shared_memory_bytes,
        )
        if plan is None or not plan.grid_fits():
            raise ValueError("factorized linear has no launchable pair-projection plan")
        return plan

    def resolve_token_projection(
        self,
        problem: FactorizedLinearProblem,
        shared_memory_bytes: int,
        *,
        target: TargetDescriptor | None = None,
    ) -> FactorizedLinearPlan:
        plan = _make_token_projection_plan(
            problem,
            self.token_projection.select(problem, target),
            shared_memory_bytes,
        )
        if plan is None or not plan.grid_fits():
            raise ValueError("factorized linear has no launchable token-projection plan")
        return plan

    def resolve_backward_gemm(
        self,
        num_rows: int,
        out_channels: int,
        reduction_channels: int,
        dtype: torch.dtype,
        input_precision: str,
        shared_memory_bytes: int,
        *,
        weight_operands: int = 1,
        target: TargetDescriptor | None = None,
    ) -> FactorizedLinearPlan:
        problem = FactorizedLinearProblem(
            batch_size=max(1, num_rows),
            tokens=1,
            pair_channels=reduction_channels,
            token_channels=reduction_channels,
            output_channels=max(1, out_channels),
            dtype=dtype,
            input_precision=input_precision,
        )
        config = self.backward_gemm.select(problem, target)
        block_reduction = min(
            config.block_reduction,
            max(MIN_DOT_BLOCK, next_power_of_two(max(1, reduction_channels))),
        )
        useful_channels = max(MIN_DOT_BLOCK, next_power_of_two(max(1, out_channels)))
        tile = narrowed_dot_tile(
            (
                (config.block_rows, block_channels)
                for block_channels in halved_dot_blocks(min(config.block_channels, useful_channels))
            ),
            block_reduction,
            dtype.itemsize,
            shared_memory_bytes,
            operands=weight_operands,
            buffers=config.num_stages,
        )
        if tile is None:
            raise ValueError("factorized linear has no launchable backward GEMM plan")
        block_rows, block_channels = tile
        plan = FactorizedLinearPlan(
            grid=feature_grid(
                ceil_div(max(1, num_rows), block_rows),
                ceil_div(max(1, out_channels), block_channels),
            ),
            block_rows=block_rows,
            block_channels=block_channels,
            block_reduction=block_reduction,
            num_warps=config.num_warps,
            num_stages=config.num_stages,
            input_precision=input_precision,
        )
        if not plan.grid_fits():
            raise ValueError("factorized linear backward GEMM grid exceeds CUDA limits")
        return plan

    def resolve_weight_backward(
        self,
        rows: int,
        output_channels: int,
        input_channels: int,
        directions: int,
        dtype: torch.dtype,
        input_precision: str,
        shared_memory_bytes: int,
        *,
        target: TargetDescriptor | None = None,
    ) -> WeightBackwardPlan:
        problem = FactorizedLinearProblem(
            batch_size=max(1, rows),
            tokens=1,
            pair_channels=input_channels if directions == 1 else 0,
            token_channels=input_channels if directions == 2 else 0,
            output_channels=output_channels,
            dtype=dtype,
            input_precision=input_precision,
        )
        config = self.weight_backward.select(problem, target)
        block_inputs = min(config.block_channels, max(MIN_DOT_BLOCK, next_power_of_two(input_channels)))
        useful_out = max(MIN_DOT_BLOCK, next_power_of_two(output_channels))
        block_reduction = min(config.block_reduction, max(MIN_DOT_BLOCK, next_power_of_two(max(1, rows))))
        tile = narrowed_dot_tile(
            (
                (block_c, block_n)
                for block_c in halved_dot_blocks(min(config.block_rows, useful_out))
                for block_n in halved_dot_blocks(block_inputs)
            ),
            block_reduction,
            dtype.itemsize,
            shared_memory_bytes,
            operands=1,
            buffers=config.num_stages,
        )
        if tile is None:
            raise ValueError("factorized linear has no launchable weight-backward plan")
        block_c, block_n = tile
        partial_bytes = output_channels * input_channels * directions * torch.float32.itemsize
        tiles = ceil_div(output_channels, block_c) * ceil_div(input_channels, block_n)
        sm_count = (
            target.resources.multiprocessor_count
            if target is not None and target.resources.multiprocessor_count is not None
            else 128
        )
        # Cover two waves without starving the reduction pipeline of work.
        num_splits = max(
            1,
            min(
                _MAX_WEIGHT_SPLITS,
                _WEIGHT_WORKSPACE_BYTES // partial_bytes,
                (2 * sm_count) // (directions * tiles),
                ceil_div(rows, 2 * config.num_stages * block_reduction),
            ),
        )
        return WeightBackwardPlan(
            tiles=tiles,
            num_splits=num_splits,
            block_channels=block_c,
            block_inputs=block_n,
            block_reduction=block_reduction,
            num_warps=config.num_warps,
            num_stages=config.num_stages,
            input_precision=input_precision,
        )

    def supports(self, problem: FactorizedLinearProblem, shared_memory_bytes: int) -> bool:
        for config in self.pair_projection.candidates(problem):
            plan = _make_pair_projection_plan(problem, config, shared_memory_bytes)
            if plan is None or not plan.grid_fits():
                return False
        for config in self.token_projection.candidates(problem):
            plan = _make_token_projection_plan(problem, config, shared_memory_bytes)
            if plan is None or not plan.grid_fits():
                return False
        return True


class SegmentedFactorizedLinearPhase(Enum):
    TOKEN_PROJECTION = "token_projection"
    PAIR_PROJECTION = "pair_projection"
    TOKEN_REDUCTION = "token_reduction"


@dataclass(frozen=True, slots=True)
class SegmentedFactorizedLinearProblem:

    num_samples: int
    total_pair_rows: int
    total_token_rows: int
    pair_channels: int
    token_channels: int
    output_channels: int
    dtype: torch.dtype
    input_precision: str
    groups: int = 1

    def __post_init__(self) -> None:
        validate_positive_parameters(
            num_samples=self.num_samples,
            output_channels=self.output_channels,
            groups=self.groups,
        )


@dataclass(frozen=True, slots=True)
class SegmentedFactorizedLinearConfig:
    block_rows: int
    block_channels: int
    block_reduction: int
    num_warps: int
    num_stages: int
    programs_per_multiprocessor: int

    def __post_init__(self) -> None:
        validate_positive_parameters(
            block_rows=self.block_rows,
            block_channels=self.block_channels,
            block_reduction=self.block_reduction,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
            programs_per_multiprocessor=self.programs_per_multiprocessor,
        )
        require_power_of_two("block_rows", self.block_rows)
        require_dot_block("block_channels", self.block_channels)
        require_dot_block("block_reduction", self.block_reduction)


@dataclass(frozen=True, slots=True)
class SegmentedFactorizedLinearRule:

    config: SegmentedFactorizedLinearConfig
    dtypes: tuple[torch.dtype, ...] | None = None
    min_channels: int = 0
    max_channels: int | None = None
    min_pair_rows: int = 0
    min_pair_channels: int = 0
    channel_alignment: int = 1

    def can_implement(self, problem: SegmentedFactorizedLinearProblem) -> bool:
        return (
            (self.dtypes is None or problem.dtype in self.dtypes)
            and problem.pair_channels >= self.min_pair_channels
            and _channels_aligned(problem, self.channel_alignment)
            and problem.output_channels >= self.min_channels
            and (self.max_channels is None or problem.output_channels <= self.max_channels)
        )

    def is_preferred(self, problem: SegmentedFactorizedLinearProblem) -> bool:
        return self.can_implement(problem) and problem.total_pair_rows >= self.min_pair_rows


@dataclass(frozen=True, slots=True)
class SegmentedFactorizedLinearPhaseProfile:
    generic: LaunchProfile[SegmentedFactorizedLinearProblem, SegmentedFactorizedLinearConfig]
    target_deltas: tuple[
        TargetProfile[LaunchProfileDelta[SegmentedFactorizedLinearProblem, SegmentedFactorizedLinearConfig]],
        ...,
    ] = ()


@dataclass(frozen=True, slots=True)
class SegmentedFactorizedLinearPlan:
    phase: SegmentedFactorizedLinearPhase
    grid: tuple[int, ...]
    block_rows: int
    block_channels: int
    block_reduction: int
    num_warps: int
    num_stages: int
    input_precision: str

    def grid_fits(self) -> bool:
        if self.phase is SegmentedFactorizedLinearPhase.TOKEN_REDUCTION:
            return self.grid[0] > 0
        if len(self.grid) == 1:
            return grid_3d_fits((self.grid[0], 1, 1))
        return _projection_grid_fits(self.grid)


@dataclass(frozen=True, slots=True)
class SegmentedFactorizedLinearExecutionPlan:

    problem: SegmentedFactorizedLinearProblem
    token_projection: SegmentedFactorizedLinearPlan
    pair_projection: SegmentedFactorizedLinearPlan


@dataclass(frozen=True, slots=True, eq=False)
class SegmentedFactorizedLinearScheduleCatalog:
    token_projection: SegmentedFactorizedLinearPhaseProfile
    pair_projection: SegmentedFactorizedLinearPhaseProfile
    token_reduction: SegmentedFactorizedLinearPhaseProfile

    def resolve(
        self,
        problem: SegmentedFactorizedLinearProblem,
        phase: SegmentedFactorizedLinearPhase,
        shared_memory_bytes: int,
        *,
        target: TargetDescriptor | None,
        portable: bool = False,
    ) -> SegmentedFactorizedLinearPlan:
        profile = self._profile(phase)
        config = select_launch_config(
            problem, profile.generic, target=None if portable else target, target_deltas=profile.target_deltas
        )
        plan = self._make_plan(
            problem,
            phase,
            config,
            shared_memory_bytes,
            target=target,
            portable=portable,
        )
        if plan is None or not plan.grid_fits():
            raise ValueError(f"segmented factorized linear has no launchable {phase.value} plan")
        return plan

    def supports(
        self,
        problem: SegmentedFactorizedLinearProblem,
        phase: SegmentedFactorizedLinearPhase,
        shared_memory_bytes: int,
    ) -> bool:
        profile = self._profile(phase)
        return all(
            (plan := self._make_plan(problem, phase, config, shared_memory_bytes, target=None, portable=True))
            is not None
            and plan.grid_fits()
            for config in select_launch_candidates(
                problem,
                profile.generic,
                target_deltas=profile.target_deltas,
            )
        )

    def _make_plan(
        self,
        problem: SegmentedFactorizedLinearProblem,
        phase: SegmentedFactorizedLinearPhase,
        config: SegmentedFactorizedLinearConfig,
        shared_memory_bytes: int,
        *,
        target: TargetDescriptor | None,
        portable: bool,
    ) -> SegmentedFactorizedLinearPlan | None:
        if phase is SegmentedFactorizedLinearPhase.TOKEN_REDUCTION:
            if config.block_rows != 1:
                return None
            block_rows = config.block_rows
            block_channels = min(
                config.block_channels, max(MIN_DOT_BLOCK, next_power_of_two(problem.groups * problem.output_channels))
            )
            block_reduction = config.block_reduction
        else:
            reduction_size = (
                problem.token_channels
                if phase is SegmentedFactorizedLinearPhase.TOKEN_PROJECTION
                else problem.pair_channels
            )
            block_reduction = min(
                config.block_reduction,
                max(MIN_DOT_BLOCK, next_power_of_two(max(1, reduction_size))),
            )
            tile = narrowed_dot_tile(
                (
                    (block_rows, candidate_channels)
                    for block_rows in halved_dot_blocks(config.block_rows)
                    for candidate_channels in halved_dot_blocks(
                        min(config.block_channels, max(MIN_DOT_BLOCK, next_power_of_two(problem.output_channels)))
                    )
                ),
                block_reduction,
                problem.dtype.itemsize,
                shared_memory_bytes,
                operands=2 if phase is SegmentedFactorizedLinearPhase.TOKEN_PROJECTION else 1,
                buffers=config.num_stages,
            )
            if tile is None:
                return None
            block_rows, block_channels = tile

        if phase is SegmentedFactorizedLinearPhase.TOKEN_PROJECTION:
            grid: tuple[int, ...] = feature_grid(
                ceil_div(problem.total_token_rows, block_rows),
                ceil_div(problem.output_channels, block_channels),
            )
        elif phase is SegmentedFactorizedLinearPhase.TOKEN_REDUCTION:
            tokens = problem.total_token_rows // problem.groups
            grid = (tokens * ceil_div(problem.groups * problem.output_channels, block_channels),)
        else:
            if portable:
                num_programs = 1
            else:
                if target is None or target.resources.multiprocessor_count is None:
                    raise ValueError("segmented factorized linear requires a target multiprocessor count")
                num_programs = target.resources.multiprocessor_count * config.programs_per_multiprocessor
            grid = (num_programs,)
        return SegmentedFactorizedLinearPlan(
            phase=phase,
            grid=grid,
            block_rows=block_rows,
            block_channels=block_channels,
            block_reduction=block_reduction,
            num_warps=config.num_warps,
            num_stages=config.num_stages,
            input_precision=problem.input_precision,
        )

    def _profile(self, phase: SegmentedFactorizedLinearPhase) -> SegmentedFactorizedLinearPhaseProfile:
        if phase is SegmentedFactorizedLinearPhase.TOKEN_PROJECTION:
            return self.token_projection
        if phase is SegmentedFactorizedLinearPhase.PAIR_PROJECTION:
            return self.pair_projection
        if phase is SegmentedFactorizedLinearPhase.TOKEN_REDUCTION:
            return self.token_reduction
        raise ValueError(f"unknown segmented factorized-linear phase: {phase}")


def _projection_grid_fits(grid: tuple[int, ...]) -> bool:
    return len(grid) == 3 and ((grid[0] > 0) & grid_3d_fits((1, grid[1], grid[2])))


def _pair_tile_shape(block_rows: int) -> tuple[int, int]:
    block_i = 16 if block_rows >= 256 else (8 if block_rows >= 64 else 4)
    return block_i, block_rows // block_i


def _make_pair_projection_plan(
    problem: FactorizedLinearProblem,
    config: FactorizedLinearConfig,
    shared_memory_bytes: int,
) -> FactorizedLinearPlan | None:
    plan = _make_plan(
        problem,
        config,
        num_rows=problem.batch_size * problem.tokens * problem.tokens,
        reduction=config.block_reduction,
        shared_memory_bytes=shared_memory_bytes,
        weight_operands=1,
    )
    if plan is None:
        return None
    block_i, block_j = _pair_tile_shape(plan.block_rows)
    num_tiles = problem.batch_size * ceil_div(problem.tokens, block_i) * ceil_div(problem.tokens, block_j)
    return FactorizedLinearPlan(
        grid=feature_grid(
            num_tiles,
            ceil_div(problem.output_channels, plan.block_channels),
        ),
        block_rows=plan.block_rows,
        block_channels=plan.block_channels,
        block_reduction=plan.block_reduction,
        num_warps=plan.num_warps,
        num_stages=plan.num_stages,
        input_precision=plan.input_precision,
    )


def _make_token_projection_plan(
    problem: FactorizedLinearProblem,
    config: FactorizedLinearConfig,
    shared_memory_bytes: int,
) -> FactorizedLinearPlan | None:
    block_reduction = min(
        config.block_reduction,
        max(MIN_DOT_BLOCK, next_power_of_two(max(1, problem.token_channels))),
    )
    return _make_plan(
        problem,
        config,
        num_rows=problem.batch_size * problem.tokens,
        reduction=block_reduction,
        shared_memory_bytes=shared_memory_bytes,
        weight_operands=2,
    )


def _make_plan(
    problem: FactorizedLinearProblem,
    config: FactorizedLinearConfig,
    *,
    num_rows: int,
    reduction: int,
    shared_memory_bytes: int,
    weight_operands: int,
) -> FactorizedLinearPlan | None:
    useful_channels = max(MIN_DOT_BLOCK, next_power_of_two(problem.output_channels))
    tile = narrowed_dot_tile(
        (
            (block_rows, block_channels)
            for block_rows in halved_dot_blocks(config.block_rows)
            for block_channels in halved_dot_blocks(min(config.block_channels, useful_channels))
        ),
        reduction,
        problem.dtype.itemsize,
        shared_memory_bytes,
        operands=weight_operands,
        buffers=config.num_stages,
    )
    if tile is None:
        return None
    block_rows, block_channels = tile
    return FactorizedLinearPlan(
        grid=feature_grid(
            ceil_div(num_rows, block_rows),
            ceil_div(problem.output_channels, block_channels),
        ),
        block_rows=block_rows,
        block_channels=block_channels,
        block_reduction=reduction,
        num_warps=config.num_warps,
        num_stages=config.num_stages,
        input_precision=problem.input_precision,
    )
