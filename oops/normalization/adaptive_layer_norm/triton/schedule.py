# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass

import torch

from oops.core import validate_positive_parameters
from oops.core.math import ceil_div, next_power_of_two, require_power_of_two
from oops.runtime import (
    CUDA_MAX_GRID_X,
    CUDA_MAX_GRID_YZ,
    MIN_DOT_BLOCK,
    halved_dot_blocks,
    narrowed_dot_tile,
)
from oops.runtime.tiles import require_dot_block, require_num_warps
from oops.runtime.weight_gradient import DEFAULT_WEIGHT_GRADIENT_CONFIG, WeightGradientConfig

from ...layer_norm.triton.schedule import LayerNormProblem


@dataclass(frozen=True, slots=True)
class AdaptiveLayerNormProblem:
    num_rows: int
    conditioning_num_rows: int
    hidden_size: int
    conditioning_size: int
    dtype: torch.dtype
    input_precision: str
    multiprocessor_count: int = 1

    def __post_init__(self) -> None:
        validate_positive_parameters(
            num_rows=self.num_rows,
            conditioning_num_rows=self.conditioning_num_rows,
            hidden_size=self.hidden_size,
            multiprocessor_count=self.multiprocessor_count,
        )
        if self.conditioning_size < 0:
            raise ValueError("conditioning_size must be non-negative")


@dataclass(frozen=True, slots=True)
class AdaptiveLayerNormBinding:
    problem: AdaptiveLayerNormProblem | None
    forward: ProjectionPlan | None
    broadcast: tuple[bool, int, int] | None


def _sample_grid(samples: int, base_tiles: int, multiprocessors: int) -> tuple[int, int]:
    desired = min(samples, CUDA_MAX_GRID_YZ, max(1, ceil_div(multiprocessors, base_tiles)))
    span = ceil_div(samples, desired)
    return span, ceil_div(samples, span)


def _tile_grid(rows: int, channels: int) -> tuple[tuple[int, int], tuple[int, int]]:
    grid = (min(rows, CUDA_MAX_GRID_X), min(channels, CUDA_MAX_GRID_YZ))
    return grid, (ceil_div(rows, grid[0]), ceil_div(channels, grid[1]))


def _row_grid(rows: int) -> tuple[int, int]:
    grid = min(rows, CUDA_MAX_GRID_X)
    return grid, ceil_div(rows, grid)


@dataclass(frozen=True, slots=True)
class ProjectionConfig:
    block_rows: int
    block_channels: int
    block_reduction: int | None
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
        if self.block_reduction is not None:
            require_dot_block("block_reduction", self.block_reduction)


@dataclass(frozen=True, slots=True)
class AdaptiveLayerNormBackwardConfig:
    tile_elements: int = 2048
    max_block_rows: int = 32
    max_partial_blocks: int = 1024
    num_warps: int = 4
    projection_tile: int = 32
    projection_reduction: int = 32
    weight_gradient: WeightGradientConfig = DEFAULT_WEIGHT_GRADIENT_CONFIG
    projection_num_warps: int = 4
    parameter_block: int = 256
    parameter_num_warps: int = 4

    def __post_init__(self) -> None:
        require_power_of_two("adaptive_layer_norm tile_elements", self.tile_elements)
        require_power_of_two("adaptive_layer_norm max_block_rows", self.max_block_rows)
        require_power_of_two("adaptive_layer_norm max_partial_blocks", self.max_partial_blocks)
        require_num_warps("adaptive_layer_norm num_warps", self.num_warps)
        require_dot_block("projection_tile", self.projection_tile)
        require_dot_block("projection_reduction", self.projection_reduction)
        require_num_warps("adaptive_layer_norm projection_num_warps", self.projection_num_warps)
        require_power_of_two("adaptive_layer_norm parameter_block", self.parameter_block)
        require_num_warps("adaptive_layer_norm parameter_num_warps", self.parameter_num_warps)


@dataclass(frozen=True, slots=True)
class AdaptiveLayerNormForwardRule:
    config: ProjectionConfig
    min_tiles_per_sm: int = 0
    min_hidden_size: int = 0
    min_conditioning_size: int = 0
    dtypes: tuple[torch.dtype, ...] | None = None
    alignment: int = 1

    def can_implement(self, problem: AdaptiveLayerNormProblem) -> bool:
        return (
            (self.dtypes is None or problem.dtype in self.dtypes)
            and problem.hidden_size % self.alignment == 0
            and problem.conditioning_size % self.alignment == 0
        )

    def is_preferred(self, problem: AdaptiveLayerNormProblem) -> bool:
        if not self.can_implement(problem):
            return False
        if problem.hidden_size < self.min_hidden_size or problem.conditioning_size < self.min_conditioning_size:
            return False
        if self.min_tiles_per_sm > 0:
            tiles = ceil_div(problem.conditioning_num_rows, self.config.block_rows) * ceil_div(
                problem.hidden_size, self.config.block_channels
            )
            if tiles < problem.multiprocessor_count * self.min_tiles_per_sm:
                return False
        return True


@dataclass(frozen=True, slots=True)
class AdaptiveLayerNormBackwardRule:
    config: AdaptiveLayerNormBackwardConfig
    min_rows: int = 0
    min_hidden_size: int = 0
    min_conditioning_size: int = 0
    dtypes: tuple[torch.dtype, ...] | None = None
    min_weight_tiles_per_sm: int = 0
    alignment: int = 1

    def can_implement(self, problem: AdaptiveLayerNormProblem) -> bool:
        return (
            (self.dtypes is None or problem.dtype in self.dtypes)
            and problem.hidden_size % self.alignment == 0
            and problem.conditioning_size % self.alignment == 0
        )

    def is_preferred(self, problem: AdaptiveLayerNormProblem) -> bool:
        if not self.can_implement(problem):
            return False
        if self.min_weight_tiles_per_sm:
            tile = self.config.weight_gradient
            tiles = ceil_div(2 * problem.hidden_size, tile.block_m) * ceil_div(problem.conditioning_size, tile.block_n)
            if tiles < problem.multiprocessor_count * self.min_weight_tiles_per_sm:
                return False
        return (
            problem.conditioning_num_rows >= self.min_rows
            and problem.hidden_size >= self.min_hidden_size
            and problem.conditioning_size >= self.min_conditioning_size
        )


@dataclass(frozen=True, slots=True)
class ProjectionPlan:
    channel_tiles: int
    input_block: int
    conditioning_block: int
    block_rows: int
    block_channels: int
    block_reduction: int
    num_warps: int
    num_stages: int
    input_precision: str


def _make_projection_plan(
    problem: AdaptiveLayerNormProblem,
    config: ProjectionConfig,
    shared_memory_bytes: int,
    *,
    weight_operands: int = 2,
) -> ProjectionPlan:
    input_block = LayerNormProblem(problem.num_rows, problem.hidden_size, problem.dtype).block_columns
    conditioning_block = (
        LayerNormProblem(problem.conditioning_num_rows, problem.conditioning_size, problem.dtype).block_columns
        if problem.conditioning_size
        else 1
    )
    # Dot reduction tiles meet the minimum MMA width; normalization uses logical K.
    resident = max(MIN_DOT_BLOCK, next_power_of_two(max(1, problem.conditioning_size)))
    preferred = min(config.block_reduction, resident) if config.block_reduction is not None else resident
    for block_reduction in halved_dot_blocks(preferred):
        buffers = config.num_stages if config.block_reduction is not None else 1
        tile = narrowed_dot_tile(
            ((config.block_rows, candidate) for candidate in halved_dot_blocks(config.block_channels)),
            block_reduction,
            problem.dtype.itemsize,
            shared_memory_bytes,
            operands=weight_operands,
            buffers=buffers,
        )
        if tile is not None:
            block_rows, block_channels = tile
            stages = 1 if config.block_reduction is None and block_reduction < resident else config.num_stages
            return ProjectionPlan(
                channel_tiles=ceil_div(problem.hidden_size, block_channels),
                input_block=input_block,
                conditioning_block=conditioning_block,
                block_rows=block_rows,
                block_channels=block_channels,
                block_reduction=block_reduction,
                num_warps=config.num_warps,
                num_stages=stages,
                input_precision=problem.input_precision,
            )
    # Guaranteed minimal MMA tile fallback so general hidden/conditioning widths never fail tile admission.
    block_rows = MIN_DOT_BLOCK
    block_channels = MIN_DOT_BLOCK
    block_reduction = MIN_DOT_BLOCK
    return ProjectionPlan(
        channel_tiles=ceil_div(problem.hidden_size, block_channels),
        input_block=input_block,
        conditioning_block=conditioning_block,
        block_rows=block_rows,
        block_channels=block_channels,
        block_reduction=block_reduction,
        num_warps=config.num_warps,
        num_stages=1,
        input_precision=problem.input_precision,
    )
