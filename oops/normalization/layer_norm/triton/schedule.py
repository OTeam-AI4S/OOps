# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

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
from oops.core.math import ceil_div, next_power_of_two

MAX_RESIDENT_COLUMNS = 8192
_STREAMED_COLUMNS = 2048
AFFINE_PARTIAL_ROWS_PER_PARTITION = 1024


@dataclass(frozen=True, slots=True)
class ForwardWidthOverride:

    block_columns: int
    block_rows: int
    half_num_warps: int
    float32_num_warps: int


@dataclass(frozen=True, slots=True)
class BackwardWidthBand:

    max_block_columns: int | None
    block_rows: int


@dataclass(frozen=True, slots=True)
class LayerNormLaunchPolicy:

    forward_tile_elements: int
    forward_max_block_rows: int
    forward_min_programs: int
    forward_warp_elements: int
    forward_max_num_warps: int
    forward_width_overrides: tuple[ForwardWidthOverride, ...]
    backward_width_bands: tuple[BackwardWidthBand, ...]
    backward_min_programs: int
    backward_warp_columns: int
    backward_max_num_warps: int
    backward_tile_elements: int | None = None
    backward_max_affine_blocks: int = 1024
    backward_reduce_block_rows: int = 64
    backward_reduce_block_columns: int = 16
    backward_reduce_num_warps: int = 2


@dataclass(frozen=True, slots=True)
class LayerNormTileConfig:

    block_rows: int
    num_warps: int
    rows_per_tile: int | None = None


def _resolve_forward_tile(
    policy: LayerNormLaunchPolicy,
    dtype: torch.dtype,
    num_rows: int,
    block_columns: int,
) -> LayerNormTileConfig:
    for override in policy.forward_width_overrides:
        if block_columns == override.block_columns:
            num_warps = override.float32_num_warps if dtype is torch.float32 else override.half_num_warps
            return LayerNormTileConfig(override.block_rows, num_warps)

    block_rows = min(
        max(policy.forward_tile_elements // block_columns, 1),
        policy.forward_max_block_rows,
    )
    block_rows = min(block_rows, _row_occupancy_cap(num_rows, policy.forward_min_programs))
    num_warps = min(
        max((block_rows * block_columns) // policy.forward_warp_elements, 1),
        policy.forward_max_num_warps,
    )
    return LayerNormTileConfig(block_rows, num_warps)


def _resolve_backward_tile(
    policy: LayerNormLaunchPolicy,
    num_rows: int,
    block_columns: int,
) -> LayerNormTileConfig:
    grid_rows = _backward_grid_block_rows(policy, block_columns)
    block_rows = min(grid_rows, _row_occupancy_cap(num_rows, policy.backward_min_programs))
    # Each lane may carry two FP32 affine accumulators alongside the row
    # statistics and input VJP. Process large blocks in sequential tiles,
    # keeping the same grid and one affine partial per program.
    rows_per_tile = None
    max_warps = policy.backward_max_num_warps
    if policy.backward_tile_elements is not None and grid_rows * block_columns > 2048:
        rows_per_tile = min(block_rows, max(1, policy.backward_tile_elements // block_columns))
        # Keep at least 16 elements per lane when several warps share a tile.
        max_warps = min(max_warps, max(1, rows_per_tile * block_columns // 512))
    tile_elements = (rows_per_tile or block_rows) * block_columns
    num_warps = min(
        max(block_columns // policy.backward_warp_columns, tile_elements // 2048, 1),
        max_warps,
    )
    return LayerNormTileConfig(block_rows, num_warps, rows_per_tile)


def _backward_grid_block_rows(policy: LayerNormLaunchPolicy, block_columns: int) -> int:
    for band in policy.backward_width_bands:
        if band.max_block_columns is None or block_columns <= band.max_block_columns:
            return band.block_rows
    raise ValueError("backward_width_bands must end in an unbounded band")


PORTABLE_POLICY = LayerNormLaunchPolicy(
    forward_tile_elements=2048,
    forward_max_block_rows=64,
    forward_min_programs=256,
    forward_warp_elements=2048,
    forward_max_num_warps=4,
    forward_width_overrides=(
        ForwardWidthOverride(
            block_columns=128,
            block_rows=4,
            half_num_warps=1,
            float32_num_warps=1,
        ),
    ),
    backward_width_bands=(
        BackwardWidthBand(max_block_columns=128, block_rows=16),
        BackwardWidthBand(max_block_columns=2048, block_rows=8),
        BackwardWidthBand(max_block_columns=None, block_rows=4),
    ),
    backward_min_programs=256,
    backward_warp_columns=512,
    backward_max_num_warps=8,
    backward_tile_elements=1024,
)


@dataclass(frozen=True, slots=True)
class BackwardRowTiles:
    value_elements: int
    affine_elements: int
    warp_columns: int
    max_warps: int


@dataclass(frozen=True, slots=True)
class LayerNormProblem:
    num_rows: int
    num_columns: int
    dtype: torch.dtype
    packed_full_backward: bool = False

    def __post_init__(self) -> None:
        validate_positive_parameters(num_rows=self.num_rows, num_columns=self.num_columns)

    @property
    def block_columns(self) -> int:
        if self.num_columns > MAX_RESIDENT_COLUMNS:
            return _STREAMED_COLUMNS
        return next_power_of_two(self.num_columns)

    @property
    def is_cacheable(self) -> bool:
        return type(self.num_rows) is int and type(self.num_columns) is int


@dataclass(frozen=True, slots=True)
class LayerNormPhaseProfile:
    generic: LaunchProfile[LayerNormProblem, LayerNormLaunchPolicy]
    target_deltas: tuple[TargetProfile[LaunchProfileDelta[LayerNormProblem, LayerNormLaunchPolicy]], ...] = ()

    def select(self, problem: LayerNormProblem, target: TargetDescriptor | None) -> LayerNormLaunchPolicy:
        return select_launch_config(problem, self.generic, target=target, target_deltas=self.target_deltas)


@dataclass(frozen=True, slots=True)
class LayerNormPlan:
    grid: tuple[int]
    block_rows: int
    block_columns: int
    num_warps: int
    rows_per_tile: int | None = None
    max_affine_blocks: int = 1024
    reduce_block_rows: int = 64
    reduce_block_columns: int = 16
    reduce_num_warps: int = 2


def _resolve_backward_launch_tile(
    plan: LayerNormPlan,
    num_columns: int,
    dtype: torch.dtype,
    *,
    row_tiles: BackwardRowTiles | None,
    need_grad_input: bool,
    need_grad_weight: bool,
    need_grad_bias: bool,
) -> tuple[int, int]:
    rows_per_tile = plan.rows_per_tile or plan.block_rows
    num_warps = plan.num_warps
    full_backward = need_grad_input and (need_grad_weight or need_grad_bias)
    if row_tiles is not None:
        # An explicit target tile replaces the portable residency budget and
        # retains the warp allocation for the full block.
        tile_elements = row_tiles.value_elements if need_grad_input or need_grad_weight else row_tiles.affine_elements
        rows_per_tile = min(plan.block_rows, max(1, tile_elements // plan.block_columns))
        num_warps = max(num_warps, min(row_tiles.max_warps, plan.block_rows * plan.block_columns // 2048))
        if full_backward:
            num_warps = max(num_warps, min(row_tiles.max_warps, plan.block_columns // row_tiles.warp_columns))
    elif (
        plan.block_columns == MAX_RESIDENT_COLUMNS
        and plan.block_rows > 1
        and (need_grad_input or (need_grad_weight and dtype is torch.float32))
    ):
        rows_per_tile = 1
        if full_backward:
            num_warps = max(num_warps, 8)
    if num_columns > plan.block_columns:
        # Stream columns with all the rows contributing to each affine partial.
        rows_per_tile = plan.block_rows
        num_warps = max(num_warps, 8)
    return rows_per_tile, num_warps


@dataclass(frozen=True, slots=True, eq=False)
class LayerNormScheduleCatalog:
    forward: LayerNormPhaseProfile
    backward: LayerNormPhaseProfile

    def resolve_forward(
        self,
        problem: LayerNormProblem,
        *,
        target: TargetDescriptor | None = None,
    ) -> LayerNormPlan:
        if problem.is_cacheable and not torch.compiler.is_compiling():
            return _cached_resolve_forward(self, problem, target)
        return _resolve_forward(self, problem, target)

    def resolve_backward(
        self,
        problem: LayerNormProblem,
        *,
        target: TargetDescriptor | None = None,
    ) -> LayerNormPlan:
        if problem.is_cacheable and not torch.compiler.is_compiling():
            return _cached_resolve_backward(self, problem, target)
        return _resolve_backward(self, problem, target)


def _row_occupancy_cap(num_rows: int, min_programs: int) -> int:
    cap = max(1, num_rows // min_programs)
    return 1 << (cap.bit_length() - 1)


def _resolve_forward(
    catalog: LayerNormScheduleCatalog,
    problem: LayerNormProblem,
    target: TargetDescriptor | None,
) -> LayerNormPlan:
    return _make_forward_plan(problem, catalog.forward.select(problem, target))


def _resolve_backward(
    catalog: LayerNormScheduleCatalog,
    problem: LayerNormProblem,
    target: TargetDescriptor | None,
) -> LayerNormPlan:
    return _make_backward_plan(problem, catalog.backward.select(problem, target))


_cached_resolve_forward = lru_cache(maxsize=1024)(_resolve_forward)
_cached_resolve_backward = lru_cache(maxsize=1024)(_resolve_backward)


def _make_forward_plan(problem: LayerNormProblem, policy: LayerNormLaunchPolicy) -> LayerNormPlan:
    config = _resolve_forward_tile(
        policy,
        problem.dtype,
        problem.num_rows,
        problem.block_columns,
    )
    warps = policy.forward_max_num_warps if problem.num_columns > problem.block_columns else config.num_warps
    return _make_plan(problem, config.block_rows, warps)


def _make_backward_plan(problem: LayerNormProblem, policy: LayerNormLaunchPolicy) -> LayerNormPlan:
    config = _resolve_backward_tile(policy, problem.num_rows, problem.block_columns)
    return LayerNormPlan(
        grid=(ceil_div(problem.num_rows, config.block_rows),),
        block_rows=config.block_rows,
        block_columns=problem.block_columns,
        num_warps=config.num_warps,
        rows_per_tile=config.rows_per_tile,
        max_affine_blocks=policy.backward_max_affine_blocks,
        reduce_block_rows=policy.backward_reduce_block_rows,
        reduce_block_columns=policy.backward_reduce_block_columns,
        reduce_num_warps=policy.backward_reduce_num_warps,
    )


def _make_plan(
    problem: LayerNormProblem, block_rows: int, num_warps: int, *, rows_per_tile: int | None = None
) -> LayerNormPlan:
    return LayerNormPlan(
        grid=(ceil_div(problem.num_rows, block_rows),),
        block_rows=block_rows,
        block_columns=problem.block_columns,
        num_warps=num_warps,
        rows_per_tile=rows_per_tile,
    )
