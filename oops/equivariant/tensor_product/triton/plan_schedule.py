# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from oops.core import LaunchProfile, select_launch_config, validate_positive_parameters
from oops.core.math import require_power_of_two
from oops.runtime import is_compiling
from oops.runtime.tiles import require_num_warps

from .coupling_schedule import _persistent_grid


@dataclass(frozen=True, slots=True)
class TensorProductPlanProblem:
    batches: int
    num_tiles: int
    max_dim: int
    has_dense_mode: bool = False
    shared_weights: bool = False


@dataclass(frozen=True, slots=True)
class TensorProductPlanConfig:
    block_channels: int = 64
    block_pairs: int = 32
    block_output_channels: int = 32
    num_warps: int = 4
    persistent_waves: int = 16

    def __post_init__(self) -> None:
        validate_positive_parameters(
            block_channels=self.block_channels,
            block_pairs=self.block_pairs,
            block_output_channels=self.block_output_channels,
            num_warps=self.num_warps,
            persistent_waves=self.persistent_waves,
        )
        for name in ("block_channels", "block_pairs", "block_output_channels"):
            require_power_of_two(f"tensor-product plan {name}", getattr(self, name))
        require_num_warps("tensor-product plan num_warps", self.num_warps)


@dataclass(frozen=True, slots=True)
class TensorProductPlanRule:
    config: TensorProductPlanConfig
    require_dense_mode: bool = False
    require_shared_weights: bool = False

    def can_implement(self, problem: TensorProductPlanProblem) -> bool:
        if self.require_dense_mode and not problem.has_dense_mode:
            return False
        if self.require_shared_weights and not problem.shared_weights:
            return False
        return True

    def is_preferred(self, problem: TensorProductPlanProblem) -> bool:
        return self.can_implement(problem)


@dataclass(frozen=True, slots=True)
class TensorProductPlanLaunch:
    problem: TensorProductPlanProblem
    config: TensorProductPlanConfig
    input_precision: str
    grid: tuple[int]


@dataclass(frozen=True, slots=True)
class TensorProductPlanSchedule:
    profile: LaunchProfile[TensorProductPlanProblem, TensorProductPlanConfig]
    multiprocessor_count: int = 128

    def select_config(self, problem: TensorProductPlanProblem) -> TensorProductPlanConfig:
        if is_compiling():
            return select_launch_config(problem, self.profile)
        return _select_cached_plan_config(
            self.profile,
            problem.has_dense_mode,
            problem.shared_weights,
        )

    def resolve(
        self,
        problem: TensorProductPlanProblem,
        input_precision: str,
    ) -> TensorProductPlanLaunch:
        config = self.select_config(problem)
        grid = _persistent_grid(
            problem.batches * problem.num_tiles,
            self.multiprocessor_count,
            config.persistent_waves,
        )
        return TensorProductPlanLaunch(
            problem=problem,
            config=config,
            input_precision=input_precision,
            grid=grid,
        )


@lru_cache(maxsize=128)
def _select_cached_plan_config(
    profile: LaunchProfile[TensorProductPlanProblem, TensorProductPlanConfig],
    has_dense_mode: bool,
    shared_weights: bool,
) -> TensorProductPlanConfig:
    problem = TensorProductPlanProblem(
        batches=1,
        num_tiles=1,
        max_dim=1,
        has_dense_mode=has_dense_mode,
        shared_weights=shared_weights,
    )
    return select_launch_config(problem, profile)
