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

from dataclasses import dataclass, replace
from typing import Generic, TypeVar

import torch

from oops.core import (
    LaunchProfile,
    LaunchProfileDelta,
    TargetDescriptor,
    TargetProfile,
    select_launch_config,
    validate_positive_parameters,
)
from oops.core._math import _ceil_div, _next_power_of_two, _require_power_of_two
from oops.runtime import CUDA_MAX_GRID_X, CUDA_MAX_GRID_YZ, dot_tile_shared_bytes, halved_dot_blocks, narrowed_dot_tile

_ProblemT = TypeVar("_ProblemT")
_ConfigT = TypeVar("_ConfigT")


@dataclass(frozen=True, slots=True)
class GateLinearProblem:
    rows: int
    out_channels: int
    in_channels: int
    dtype: torch.dtype
    input_precision: str

    @property
    def output_elements(self) -> int:
        return self.rows * self.out_channels


@dataclass(frozen=True, slots=True)
class GateProjectionProblem:
    rows: int
    single_channels: int
    heads: int
    head_size: int
    dtype: torch.dtype
    input_precision: str

    @property
    def gate_channels(self) -> int:
        return self.heads * self.head_size


@dataclass(frozen=True, slots=True)
class GateProjectionConfig:
    block_rows: int = 64
    block_gate: int = 32
    block_reduction: int = 64
    num_warps: int = 4
    num_stages: int = 3
    prefer_flat_grid: bool = False

    def __post_init__(self) -> None:
        validate_positive_parameters(num_warps=self.num_warps, num_stages=self.num_stages)
        for name in ("block_rows", "block_gate", "block_reduction"):
            value = getattr(self, name)
            _require_power_of_two(f"gate {name}", value)
            if value < 16:
                raise ValueError(f"gate projection {name} must be at least 16 for tl.dot; got {value}")

    def staged_bytes(self, element_size: int) -> int:
        return dot_tile_shared_bytes(
            self.block_rows, self.block_reduction, self.block_gate, element_size, 1, buffers=self.num_stages
        )

    def grid(self, rows: int, columns: int) -> tuple[int, int]:
        return _ceil_div(rows, self.block_rows), _ceil_div(columns, self.block_gate)

    def fit_dimensions(
        self, rows: int, columns: int, reduction: int, element_size: int, shared_memory_bytes: int
    ) -> GateProjectionConfig | None:
        config = replace(
            self,
            block_rows=min(self.block_rows, max(16, _next_power_of_two(max(1, rows)))),
            block_gate=min(self.block_gate, max(16, _next_power_of_two(max(1, columns)))),
            block_reduction=min(self.block_reduction, max(16, _next_power_of_two(max(1, reduction)))),
        )
        if config.staged_bytes(element_size) <= shared_memory_bytes:
            return config
        tile = narrowed_dot_tile(
            (
                (r_block, c_block)
                for r_block in halved_dot_blocks(config.block_rows)
                for c_block in halved_dot_blocks(config.block_gate)
            ),
            config.block_reduction,
            element_size,
            shared_memory_bytes,
            operands=1,
        )
        if tile is None:
            return None
        return replace(config, block_rows=tile[0], block_gate=tile[1], num_stages=1)

    def fit(self, problem: GateProjectionProblem, shared_memory_bytes: int) -> GateProjectionConfig | None:
        return self.fit_dimensions(
            problem.rows,
            problem.gate_channels,
            problem.single_channels,
            problem.dtype.itemsize,
            shared_memory_bytes,
        )

    def fit_linear(self, problem: GateLinearProblem, shared_memory_bytes: int) -> GateProjectionConfig | None:
        return self.fit_dimensions(
            problem.rows,
            problem.out_channels,
            problem.in_channels,
            problem.dtype.itemsize,
            shared_memory_bytes,
        )


def _gate_launch_grid(grid: tuple[int, int], prefer_flat: bool) -> tuple[tuple[int, ...], bool]:
    rows, columns = grid
    flat = prefer_flat or rows > CUDA_MAX_GRID_X or columns > CUDA_MAX_GRID_YZ
    if flat:
        return (min(rows * columns, CUDA_MAX_GRID_X),), True
    return grid, False


@dataclass(frozen=True, slots=True)
class GateProjectionRule:
    config: GateProjectionConfig
    dtypes: tuple[torch.dtype, ...] | None = None
    min_values: int = 0

    def can_implement(self, problem: GateProjectionProblem) -> bool:
        return self.dtypes is None or problem.dtype in self.dtypes

    def is_preferred(self, problem: GateProjectionProblem) -> bool:
        return self.can_implement(problem) and problem.rows * problem.gate_channels >= self.min_values


@dataclass(frozen=True, slots=True)
class GateLinearRule:
    config: GateProjectionConfig
    dtypes: tuple[torch.dtype, ...] | None = None
    min_values: int = 0
    min_reduction: int = 0

    def can_implement(self, problem: GateLinearProblem) -> bool:
        return self.dtypes is None or problem.dtype in self.dtypes

    def is_preferred(self, problem: GateLinearProblem) -> bool:
        return (
            self.can_implement(problem)
            and problem.output_elements >= self.min_values
            and problem.in_channels >= self.min_reduction
        )


@dataclass(frozen=True, slots=True)
class GatePhaseProfile(Generic[_ProblemT, _ConfigT]):
    generic: LaunchProfile[_ProblemT, _ConfigT]
    target_deltas: tuple[TargetProfile[LaunchProfileDelta[_ProblemT, _ConfigT]], ...] = ()

    def select(self, problem: _ProblemT, target: TargetDescriptor | None) -> _ConfigT:
        return select_launch_config(problem, self.generic, target=target, target_deltas=self.target_deltas)


@dataclass(frozen=True, slots=True)
class GateAttentionOutputScheduleCatalog:
    projection: GatePhaseProfile[GateProjectionProblem, GateProjectionConfig]
    linear_forward: GatePhaseProfile[GateLinearProblem, GateProjectionConfig]
    backward_activation: GatePhaseProfile[GateLinearProblem, GateProjectionConfig]
