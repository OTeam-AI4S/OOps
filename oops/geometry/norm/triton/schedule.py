# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.core import (
    LaunchProfile,
    LaunchProfileDelta,
    TargetDescriptor,
    TargetProfile,
    select_launch_config,
)
from oops.core.math import require_power_of_two
from oops.runtime.tiles import require_num_warps

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


@dataclass(frozen=True, slots=True)
class SmoothedVectorNormProblem:
    rows: int
    width: int
    dtype: torch.dtype
    ragged: bool = False

    def __post_init__(self) -> None:
        if torch.compiler.is_compiling():
            torch._check(self.rows >= 0)
            torch._check(self.width >= 0)
        else:
            if self.rows < 0:
                raise ValueError("smoothed_vector_norm rows must be non-negative")
            if self.width < 0:
                raise ValueError("smoothed_vector_norm width must be non-negative")
        if self.dtype not in _SUPPORTED_DTYPES:
            raise ValueError("smoothed_vector_norm dtype must be float16, bfloat16, float32, or float64")


@dataclass(frozen=True, slots=True)
class SmoothedVectorNormConfig:
    block_channels: int
    block_rows: int
    num_warps: int = 4

    def __post_init__(self) -> None:
        require_power_of_two("smoothed_vector_norm block_channels", self.block_channels)
        require_power_of_two("smoothed_vector_norm block_rows", self.block_rows)
        require_num_warps("smoothed_vector_norm num_warps", self.num_warps)


@dataclass(frozen=True, slots=True)
class SmoothedVectorNormRule:
    config: SmoothedVectorNormConfig
    min_width: int = 0
    max_width: int | None = None
    min_rows: int = 0
    max_rows: int | None = None
    dtypes: tuple[torch.dtype, ...] | None = None
    ragged: bool | None = None

    def __post_init__(self) -> None:
        if self.min_width < 0:
            raise ValueError("smoothed_vector_norm min_width must be non-negative")
        if self.max_width is not None and self.max_width < self.min_width:
            raise ValueError("smoothed_vector_norm max_width must be >= min_width")
        if self.min_rows < 0:
            raise ValueError("smoothed_vector_norm min_rows must be non-negative")
        if self.max_rows is not None and self.max_rows < self.min_rows:
            raise ValueError("smoothed_vector_norm max_rows must be >= min_rows")
        if self.dtypes is not None and not self.dtypes:
            raise ValueError("smoothed_vector_norm dtypes must be None or non-empty")

    def can_implement(self, problem: SmoothedVectorNormProblem) -> bool:
        if self.ragged is not None and problem.ragged != self.ragged:
            return False
        return self.dtypes is None or problem.dtype in self.dtypes

    def is_preferred(self, problem: SmoothedVectorNormProblem) -> bool:
        return (
            self.can_implement(problem)
            and (self.min_width == 0 or statically_known_true(problem.width >= self.min_width))
            and (self.max_width is None or statically_known_true(problem.width <= self.max_width))
            and (self.min_rows == 0 or statically_known_true(problem.rows >= self.min_rows))
            and (self.max_rows is None or statically_known_true(problem.rows <= self.max_rows))
        )


SmoothedVectorNormDeltas = tuple[
    TargetProfile[LaunchProfileDelta[SmoothedVectorNormProblem, SmoothedVectorNormConfig]], ...
]


@dataclass(frozen=True, slots=True, eq=False)
class SmoothedVectorNormSchedule:
    dense_forward: LaunchProfile[SmoothedVectorNormProblem, SmoothedVectorNormConfig]
    dense_backward: LaunchProfile[SmoothedVectorNormProblem, SmoothedVectorNormConfig]
    ragged: LaunchProfile[SmoothedVectorNormProblem, SmoothedVectorNormConfig]
    dense_forward_deltas: SmoothedVectorNormDeltas = ()
    dense_backward_deltas: SmoothedVectorNormDeltas = ()
    ragged_deltas: SmoothedVectorNormDeltas = ()

    def resolve_dense_forward(
        self,
        problem: SmoothedVectorNormProblem,
        *,
        target: TargetDescriptor | None,
    ) -> SmoothedVectorNormConfig:
        return select_launch_config(
            problem,
            self.dense_forward,
            target=target,
            target_deltas=self.dense_forward_deltas,
        )

    def resolve_dense_backward(
        self,
        problem: SmoothedVectorNormProblem,
        *,
        target: TargetDescriptor | None,
    ) -> SmoothedVectorNormConfig:
        return select_launch_config(
            problem,
            self.dense_backward,
            target=target,
            target_deltas=self.dense_backward_deltas,
        )

    def resolve_ragged(
        self,
        problem: SmoothedVectorNormProblem,
        *,
        target: TargetDescriptor | None,
    ) -> SmoothedVectorNormConfig:
        return select_launch_config(
            problem,
            self.ragged,
            target=target,
            target_deltas=self.ragged_deltas,
        )
