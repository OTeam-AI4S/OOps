# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass

import torch

from oops.core import (
    LaunchProfile,
    LaunchProfileDelta,
    TargetDescriptor,
    TargetProfile,
    select_launch_config,
    target_delta_changes_config,
    validate_positive_parameters,
)
from oops.core.math import ceil_div, next_power_of_two, require_power_of_two
from oops.runtime.tiles import require_num_warps


@dataclass(frozen=True, slots=True)
class WindowGatherProblem:
    n_keys: int
    channels: int
    dtype: torch.dtype
    backward: bool

    def __post_init__(self) -> None:
        validate_positive_parameters(n_keys=self.n_keys, channels=self.channels)


@dataclass(frozen=True, slots=True)
class WindowGatherConfig:
    max_block_channels: int = 128
    element_budget: int = 4096
    csr_block_points: int = 32
    csr_num_warps: int = 4

    def __post_init__(self) -> None:
        require_power_of_two("window max_block_channels", self.max_block_channels)
        require_power_of_two("window element_budget", self.element_budget)
        require_power_of_two("window csr_block_points", self.csr_block_points)
        require_num_warps("window csr_num_warps", self.csr_num_warps)


@dataclass(frozen=True, slots=True)
class WindowGatherRule:
    config: WindowGatherConfig
    min_channels: int = 1
    dtypes: tuple[torch.dtype, ...] | None = None
    backward_only: bool = False

    def can_implement(self, problem: WindowGatherProblem) -> bool:
        if self.dtypes is not None and problem.dtype not in self.dtypes:
            return False
        if self.backward_only and not problem.backward:
            return False
        return True

    def is_preferred(self, problem: WindowGatherProblem) -> bool:
        return self.can_implement(problem) and problem.channels >= self.min_channels


@dataclass(frozen=True, slots=True)
class WindowBlockTilePlan:
    sub_queries: int
    sub_keys: int
    block_channels: int
    channel_tiles: int
    num_warps: int
    csr_block_points: int
    csr_num_warps: int
    double_precision: bool


@dataclass(frozen=True, slots=True)
class WindowGatherSchedule:
    generic: LaunchProfile[WindowGatherProblem, WindowGatherConfig]
    target_deltas: tuple[TargetProfile[LaunchProfileDelta[WindowGatherProblem, WindowGatherConfig]], ...] = ()

    def resolve(self, problem: WindowGatherProblem, *, target: TargetDescriptor | None = None) -> WindowBlockTilePlan:
        config = select_launch_config(problem, self.generic, target=target, target_deltas=self.target_deltas)
        return _make_window_block_tile_plan(problem, config)

    def target_changes_config(self, problem: WindowGatherProblem) -> bool:
        return target_delta_changes_config(problem, self.generic, self.target_deltas)


def _make_window_block_tile_plan(problem: WindowGatherProblem, config: WindowGatherConfig) -> WindowBlockTilePlan:
    channels = problem.channels
    if channels >= 256:
        raw_c = 256
    elif channels >= 128:
        raw_c = 128
    elif channels >= 64:
        raw_c = 64
    elif channels >= 32:
        raw_c = 32
    else:
        raw_c = max(16, next_power_of_two(max(channels, 1)))
    block_channels = min(config.max_block_channels, raw_c)

    # Index tiles have no channel axis. Keep their geometry independent of C.
    max_sub_keys = 128 if problem.backward else max(4, min(128, config.element_budget // block_channels))
    sub_keys = min(max_sub_keys, max(4, next_power_of_two(max(problem.n_keys, 1))))
    threads_hint = 4 if problem.backward else max(2, min(4, sub_keys * block_channels // 512))
    csr_block_points = min(config.csr_block_points, 1024 // block_channels)
    return WindowBlockTilePlan(
        sub_queries=8 if problem.backward else 4,
        sub_keys=sub_keys,
        block_channels=block_channels,
        channel_tiles=ceil_div(max(channels, 1), block_channels),
        num_warps=threads_hint,
        csr_block_points=csr_block_points,
        csr_num_warps=config.csr_num_warps,
        double_precision=problem.dtype is torch.float64,
    )
