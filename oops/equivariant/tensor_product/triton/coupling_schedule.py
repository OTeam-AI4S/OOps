# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass
from functools import cache, lru_cache

import torch
import triton.language as tl
from triton.backends.nvidia.compiler import min_dot_size
from triton.runtime import driver

from oops.core import LaunchProfile, select_launch_config, validate_positive_parameters
from oops.core.math import require_power_of_two
from oops.runtime import (
    CUDA_MAX_GRID_X,
    FLOAT32_DOT_BF16X3,
    FLOAT32_DOT_BF16X6,
    FLOAT32_DOT_BF16X9,
    is_compiling,
)
from oops.runtime.tiles import require_num_warps


def _bucket_coupling_dim(dim: int) -> int:
    if dim <= 4:
        return 4
    if dim <= 8:
        return 8
    return 16


@cache
def _adjoint_min_k(device: int, input_precision: str) -> int:
    # Triton's minimum K depends on the lowered operand type and compiler.
    bf16_dot = input_precision in (FLOAT32_DOT_BF16X3, FLOAT32_DOT_BF16X6, FLOAT32_DOT_BF16X9)
    dtype = tl.bfloat16 if bf16_dot else tl.float32
    with torch.cuda.device(device):
        return min_dot_size(driver.active.get_current_target())(dtype, dtype)[2]


def _adjoint_block_size(block: int, input_precision: str) -> int:
    return max(block, _adjoint_min_k(torch.cuda.current_device(), input_precision))


def _persistent_grid(total_tiles: int, multiprocessor_count: int, persistent_waves: int) -> tuple[int]:
    if total_tiles <= 0:
        return (1,)
    return (min(total_tiles, max(1, multiprocessor_count * persistent_waves), CUDA_MAX_GRID_X),)


@dataclass(frozen=True, slots=True)
class CouplingTensorProductProblem:
    batches: int
    left_channels: int
    right_channels: int
    output_channels: int
    left_dim: int
    right_dim: int
    output_dim: int
    shared_weights: bool = False


@dataclass(frozen=True, slots=True)
class CouplingTensorProductConfig:
    block_batches: int = 128
    block_left_channels: int = 64
    block_pairs: int = 32
    block_output_channels: int = 32
    num_warps: int = 4
    persistent_waves: int = 16

    def __post_init__(self) -> None:
        validate_positive_parameters(
            block_batches=self.block_batches,
            block_left_channels=self.block_left_channels,
            block_pairs=self.block_pairs,
            block_output_channels=self.block_output_channels,
            num_warps=self.num_warps,
            persistent_waves=self.persistent_waves,
        )
        for name in ("block_batches", "block_left_channels", "block_pairs", "block_output_channels"):
            require_power_of_two(f"coupling tensor-product {name}", getattr(self, name))
        require_num_warps("coupling tensor-product num_warps", self.num_warps)


@dataclass(frozen=True, slots=True)
class CouplingTensorProductRule:
    config: CouplingTensorProductConfig
    min_channels: int = 0
    require_shared_weights: bool = False
    max_output_channels: int | None = None

    def can_implement(self, problem: CouplingTensorProductProblem) -> bool:
        if self.require_shared_weights and not problem.shared_weights:
            return False
        if self.max_output_channels is not None and problem.output_channels > self.max_output_channels:
            return False
        return max(problem.left_channels, problem.right_channels) >= self.min_channels

    def is_preferred(self, problem: CouplingTensorProductProblem) -> bool:
        return self.can_implement(problem)


@dataclass(frozen=True, slots=True)
class CouplingTensorProductPlan:
    problem: CouplingTensorProductProblem
    config: CouplingTensorProductConfig
    input_precision: str
    grid: tuple[int]


@dataclass(frozen=True, slots=True)
class CouplingTensorProductSchedule:
    profile: LaunchProfile[CouplingTensorProductProblem, CouplingTensorProductConfig]
    multiprocessor_count: int = 128

    def select_config(self, problem: CouplingTensorProductProblem) -> CouplingTensorProductConfig:
        if is_compiling():
            return select_launch_config(problem, self.profile)
        return _select_cached_coupling_config(
            self.profile,
            problem.left_channels,
            problem.right_channels,
            problem.output_channels,
            problem.shared_weights,
        )

    def resolve(
        self,
        problem: CouplingTensorProductProblem,
        input_precision: str,
        total_tiles: int,
    ) -> CouplingTensorProductPlan:
        config = self.select_config(problem)
        grid = _persistent_grid(total_tiles, self.multiprocessor_count, config.persistent_waves)
        return CouplingTensorProductPlan(
            problem=problem,
            config=config,
            input_precision=input_precision,
            grid=grid,
        )


@lru_cache(maxsize=512)
def _select_cached_coupling_config(
    profile: LaunchProfile[CouplingTensorProductProblem, CouplingTensorProductConfig],
    left_channels: int,
    right_channels: int,
    output_channels: int,
    shared_weights: bool,
) -> CouplingTensorProductConfig:
    problem = CouplingTensorProductProblem(
        batches=1,
        left_channels=left_channels,
        right_channels=right_channels,
        output_channels=output_channels,
        left_dim=1,
        right_dim=1,
        output_dim=1,
        shared_weights=shared_weights,
    )
    return select_launch_config(problem, profile)
