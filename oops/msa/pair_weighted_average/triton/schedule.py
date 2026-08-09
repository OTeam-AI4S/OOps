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
from oops.runtime import CUDA_MAX_GRID_X

_ProblemT = TypeVar("_ProblemT")
_ConfigT = TypeVar("_ConfigT")


@dataclass(frozen=True, slots=True)
class WeightsProblem:
    batch_size: int
    tokens: int
    heads: int

    def __post_init__(self) -> None:
        validate_positive_parameters(batch_size=self.batch_size, tokens=self.tokens, heads=self.heads)


@dataclass(frozen=True, slots=True)
class WeightsConfig:
    block_heads: int
    block_keys: int
    num_warps: int

    def __post_init__(self) -> None:
        validate_positive_parameters(
            block_heads=self.block_heads,
            block_keys=self.block_keys,
            num_warps=self.num_warps,
        )
        _require_power_of_two("block_heads", self.block_heads)
        _require_power_of_two("block_keys", self.block_keys)


@dataclass(frozen=True, slots=True)
class PairWeightedAveragePhaseProfile(Generic[_ProblemT, _ConfigT]):
    generic: LaunchProfile[_ProblemT, _ConfigT]
    target_deltas: tuple[TargetProfile[LaunchProfileDelta[_ProblemT, _ConfigT]], ...] = ()

    def select(self, problem: _ProblemT, target: TargetDescriptor | None) -> _ConfigT:
        return select_launch_config(problem, self.generic, target=target, target_deltas=self.target_deltas)


@dataclass(frozen=True, slots=True)
class WeightsPlan:
    grid: tuple[int]
    logical_rows: int
    head_blocks: int
    block_rows: int
    block_heads: int
    block_keys: int
    num_warps: int


@dataclass(frozen=True, slots=True)
class PairWeightedAverageScheduleCatalog:
    weights: PairWeightedAveragePhaseProfile[WeightsProblem, WeightsConfig]

    def resolve_weights(self, problem: WeightsProblem, *, target: TargetDescriptor | None = None) -> WeightsPlan:
        return _make_weights_plan(problem, self.weights.select(problem, target))


class SegmentedPairWeightedAveragePhase(Enum):
    SOFTMAX = "softmax"
    SOFTMAX_BACKWARD = "softmax_backward"


@dataclass(frozen=True, slots=True)
class SegmentedPairWeightedAverageProblem:

    num_samples: int
    total_msa_rows: int
    total_pair_cells: int
    num_heads: int
    head_size: int
    dtype: torch.dtype
    input_precision: str
    static_groups: int = 1

    def __post_init__(self) -> None:
        validate_positive_parameters(
            num_samples=self.num_samples,
            total_msa_rows=self.total_msa_rows,
            total_pair_cells=self.total_pair_cells,
            num_heads=self.num_heads,
            head_size=self.head_size,
        )


@dataclass(frozen=True, slots=True)
class SegmentedPairWeightedAverageConfig:
    block_query: int
    block_key: int
    num_warps: int
    num_stages: int
    programs_per_multiprocessor: int

    def __post_init__(self) -> None:
        validate_positive_parameters(
            block_query=self.block_query,
            block_key=self.block_key,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
            programs_per_multiprocessor=self.programs_per_multiprocessor,
        )
        for name, value in (
            ("block_query", self.block_query),
            ("block_key", self.block_key),
        ):
            _require_power_of_two(name, value)


@dataclass(frozen=True, slots=True)
class SegmentedPairWeightedAverageRule:
    config: SegmentedPairWeightedAverageConfig
    dtypes: tuple[torch.dtype, ...]
    min_msa_rows: int = 0
    min_pair_cells: int = 0
    min_head_size: int = 0
    max_head_size: int | None = None

    def can_implement(self, problem: SegmentedPairWeightedAverageProblem) -> bool:
        return problem.dtype in self.dtypes

    def is_preferred(self, problem: SegmentedPairWeightedAverageProblem) -> bool:
        return (
            self.can_implement(problem)
            and problem.total_msa_rows >= self.min_msa_rows
            and problem.total_pair_cells >= self.min_pair_cells
            and problem.head_size >= self.min_head_size
            and (self.max_head_size is None or problem.head_size <= self.max_head_size)
        )


@dataclass(frozen=True, slots=True)
class SegmentedPairWeightedAveragePhaseProfile(Generic[_ProblemT, _ConfigT]):
    generic: LaunchProfile[_ProblemT, _ConfigT]
    target_deltas: tuple[TargetProfile[LaunchProfileDelta[_ProblemT, _ConfigT]], ...] = ()


@dataclass(frozen=True, slots=True)
class SegmentedPairWeightedAveragePlan:
    phase: SegmentedPairWeightedAveragePhase
    grid: tuple[int]
    config: SegmentedPairWeightedAverageConfig
    input_precision: str

    def grid_fits(self) -> bool:
        return 0 < self.grid[0] <= CUDA_MAX_GRID_X


@dataclass(frozen=True, slots=True, eq=False)
class SegmentedPairWeightedAverageScheduleCatalog:
    softmax: SegmentedPairWeightedAveragePhaseProfile[
        SegmentedPairWeightedAverageProblem, SegmentedPairWeightedAverageConfig
    ]
    softmax_backward: SegmentedPairWeightedAveragePhaseProfile[
        SegmentedPairWeightedAverageProblem, SegmentedPairWeightedAverageConfig
    ]

    def resolve(
        self,
        problem: SegmentedPairWeightedAverageProblem,
        phase: SegmentedPairWeightedAveragePhase,
        *,
        target: TargetDescriptor,
    ) -> SegmentedPairWeightedAveragePlan:
        profile = self._profile(phase)
        config = select_launch_config(problem, profile.generic, target=target, target_deltas=profile.target_deltas)
        multiprocessors = target.resources.multiprocessor_count
        if multiprocessors is None:
            raise ValueError("segmented pair-weighted-average requires a target multiprocessor count")
        num_programs = multiprocessors * config.programs_per_multiprocessor
        plan = SegmentedPairWeightedAveragePlan(phase, (num_programs,), config, problem.input_precision)
        if not plan.grid_fits():
            raise ValueError(f"segmented pair-weighted-average has no launchable {phase.value} plan")
        return plan

    def _profile(
        self,
        phase: SegmentedPairWeightedAveragePhase,
    ) -> SegmentedPairWeightedAveragePhaseProfile[
        SegmentedPairWeightedAverageProblem, SegmentedPairWeightedAverageConfig
    ]:
        if phase is SegmentedPairWeightedAveragePhase.SOFTMAX:
            return self.softmax
        if phase is SegmentedPairWeightedAveragePhase.SOFTMAX_BACKWARD:
            return self.softmax_backward
        raise ValueError(f"unknown segmented pair-weighted-average phase: {phase}")


def _make_weights_plan(problem: WeightsProblem, config: WeightsConfig) -> WeightsPlan:
    block_heads = min(config.block_heads, _next_power_of_two(problem.heads))
    block_keys = min(config.block_keys, _next_power_of_two(problem.tokens))
    head_blocks = _ceil_div(problem.heads, block_heads)
    logical_rows = problem.batch_size * problem.tokens * head_blocks
    capacity = max(1, 256 * config.num_warps // (block_keys * block_heads))
    block_rows = min(_next_power_of_two(logical_rows), 1 << (capacity.bit_length() - 1))
    return WeightsPlan(
        grid=(min(_ceil_div(logical_rows, block_rows), CUDA_MAX_GRID_X),),
        logical_rows=logical_rows,
        head_blocks=head_blocks,
        block_rows=block_rows,
        block_heads=block_heads,
        block_keys=block_keys,
        num_warps=config.num_warps,
    )
