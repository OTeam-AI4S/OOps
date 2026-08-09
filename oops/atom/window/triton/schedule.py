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
from oops.core._math import _ceil_div, _next_power_of_two, _require_power_of_two
from oops.runtime.tiles import _require_num_warps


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
        _require_power_of_two("window max_block_channels", self.max_block_channels)
        _require_power_of_two("window element_budget", self.element_budget)
        _require_power_of_two("window csr_block_points", self.csr_block_points)
        _require_num_warps("window csr_num_warps", self.csr_num_warps)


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
    if channels >= 128:
        raw_c = 128
    elif channels >= 64:
        raw_c = 64
    elif channels >= 32:
        raw_c = 32
    else:
        raw_c = max(16, _next_power_of_two(max(channels, 1)))
    block_channels = min(config.max_block_channels, raw_c)

    max_sub_keys = max(4, min(128, config.element_budget // block_channels))
    sub_keys = min(max_sub_keys, max(4, _next_power_of_two(max(problem.n_keys, 1))))
    threads_hint = max(2, min(8, _next_power_of_two(max(1, (sub_keys * block_channels) // 256))))
    if threads_hint not in (1, 2, 4, 8):
        threads_hint = 4
    csr_block_points = min(config.csr_block_points, 16 if block_channels >= 128 else config.csr_block_points)
    return WindowBlockTilePlan(
        sub_keys=sub_keys,
        block_channels=block_channels,
        channel_tiles=_ceil_div(max(channels, 1), block_channels),
        num_warps=threads_hint,
        csr_block_points=csr_block_points,
        csr_num_warps=config.csr_num_warps,
        double_precision=problem.dtype is torch.float64,
    )
