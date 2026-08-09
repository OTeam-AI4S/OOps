# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

from oops.core import (
    LaunchProfile,
    LaunchProfileDelta,
    TargetDescriptor,
    TargetProfile,
    select_launch_config,
    validate_positive_parameters,
)
from oops.core.math import ceil_div, next_power_of_two, require_power_of_two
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
        require_power_of_two("block_heads", self.block_heads)
        require_power_of_two("block_keys", self.block_keys)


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


def _make_weights_plan(problem: WeightsProblem, config: WeightsConfig) -> WeightsPlan:
    block_heads = min(config.block_heads, next_power_of_two(problem.heads))
    block_keys = min(config.block_keys, next_power_of_two(problem.tokens))
    head_blocks = ceil_div(problem.heads, block_heads)
    logical_rows = problem.batch_size * problem.tokens * head_blocks
    capacity = max(1, 256 * config.num_warps // (block_keys * block_heads))
    block_rows = min(next_power_of_two(logical_rows), 1 << (capacity.bit_length() - 1))
    return WeightsPlan(
        grid=(min(ceil_div(logical_rows, block_rows), CUDA_MAX_GRID_X),),
        logical_rows=logical_rows,
        head_blocks=head_blocks,
        block_rows=block_rows,
        block_heads=block_heads,
        block_keys=block_keys,
        num_warps=config.num_warps,
    )
