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
class GateMultiplyProblem:

    rows: int
    heads: int
    head_size: int
    dtype: torch.dtype

    def __post_init__(self) -> None:
        validate_positive_parameters(heads=self.heads, head_size=self.head_size)

    @property
    def gate_channels(self) -> int:
        return self.heads * self.head_size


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
class GateMultiplyConfig:

    block_rows: int
    block_columns: int
    num_warps: int
    prefer_flat_grid: bool = False

    def __post_init__(self) -> None:
        validate_positive_parameters(num_warps=self.num_warps)
        _require_power_of_two("gate block_rows", self.block_rows)
        _require_power_of_two("gate block_columns", self.block_columns)

    def blocks(self, gate_channels: int) -> tuple[int, int]:
        columns = min(self.block_columns, _next_power_of_two(max(gate_channels, 1)))
        return self.block_rows * (self.block_columns // columns), columns

    def grid(self, rows: int, gate_channels: int) -> tuple[int, int]:
        block_rows, block_columns = self.blocks(gate_channels)
        return _ceil_div(rows, block_rows), _ceil_div(gate_channels, block_columns)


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

    def grid(self, rows: int, gate_channels: int) -> tuple[int, int]:
        return _ceil_div(rows, self.block_rows), _ceil_div(gate_channels, self.block_gate)

    def fit(self, problem: GateProjectionProblem, shared_memory_bytes: int) -> GateProjectionConfig | None:
        config = replace(
            self,
            block_rows=min(self.block_rows, max(16, _next_power_of_two(problem.rows))),
            block_gate=min(self.block_gate, max(16, _next_power_of_two(problem.gate_channels))),
            block_reduction=min(self.block_reduction, max(16, _next_power_of_two(max(1, problem.single_channels)))),
        )
        element_size = problem.dtype.itemsize
        if config.staged_bytes(element_size) <= shared_memory_bytes:
            return config
        tile = narrowed_dot_tile(
            (
                (rows, columns)
                for rows in halved_dot_blocks(config.block_rows)
                for columns in halved_dot_blocks(config.block_gate)
            ),
            config.block_reduction,
            element_size,
            shared_memory_bytes,
            operands=1,
        )
        if tile is None:
            return None
        return replace(config, block_rows=tile[0], block_gate=tile[1], num_stages=1)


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
class GateMultiplyRule:

    config: GateMultiplyConfig
    dtypes: tuple[torch.dtype, ...] | None = None
    min_values: int = 0

    def can_implement(self, problem: GateMultiplyProblem) -> bool:
        return self.dtypes is None or problem.dtype in self.dtypes

    def is_preferred(self, problem: GateMultiplyProblem) -> bool:
        return self.can_implement(problem) and problem.rows * problem.gate_channels >= self.min_values


@dataclass(frozen=True, slots=True)
class GatePhaseProfile(Generic[_ProblemT, _ConfigT]):
    generic: LaunchProfile[_ProblemT, _ConfigT]
    target_deltas: tuple[TargetProfile[LaunchProfileDelta[_ProblemT, _ConfigT]], ...] = ()

    def select(self, problem: _ProblemT, target: TargetDescriptor | None) -> _ConfigT:
        return select_launch_config(problem, self.generic, target=target, target_deltas=self.target_deltas)


@dataclass(frozen=True, slots=True)
class GateAttentionOutputScheduleCatalog:
    projection: GatePhaseProfile[GateProjectionProblem, GateProjectionConfig]
    multiply_forward: GatePhaseProfile[GateMultiplyProblem, GateMultiplyConfig]
    multiply_backward: GatePhaseProfile[GateMultiplyProblem, GateMultiplyConfig]
