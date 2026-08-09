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
from typing import Literal

import torch

from oops.core import (
    LaunchProfile,
    LaunchProfileDelta,
    TargetDescriptor,
    TargetProfile,
    apply_launch_delta,
    select_launch_config,
    select_target_profile,
    validate_positive_parameters,
)
from oops.core._math import _ceil_div
from oops.runtime.tiles import _require_dot_block
from oops.runtime.weight_gradient import WeightGradientConfig

type DenseFFNPhase = Literal["gate_up_forward", "gate_up_backward", "gemm", "weight_gradient"]


@dataclass(frozen=True, slots=True)
class DenseFFNProblem:
    rows: int
    outputs: int
    inputs: int
    dtype: torch.dtype
    phase: DenseFFNPhase
    aligned: bool = True
    input_precision: str = "ieee"


@dataclass(frozen=True, slots=True)
class DenseFFNConfig(WeightGradientConfig):
    paired_dot: bool = False
    group_m: int = 8

    def __post_init__(self) -> None:
        validate_positive_parameters(
            block_m=self.block_m,
            block_n=self.block_n,
            block_k=self.block_k,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
            group_m=self.group_m,
        )
        for name in ("block_m", "block_n", "block_k"):
            _require_dot_block(name, getattr(self, name))


@dataclass(frozen=True, slots=True)
class DenseFFNRule:
    config: DenseFFNConfig
    phases: tuple[DenseFFNPhase, ...] | None = None
    dtypes: tuple[torch.dtype, ...] | None = None
    min_rows: int = 0
    max_rows: int | None = None
    min_outputs: int = 0
    min_inputs: int = 0
    min_tiles: int = 0
    require_unaligned: bool = False
    precisions: tuple[str, ...] | None = None

    def can_implement(self, problem: DenseFFNProblem) -> bool:
        if self.phases is not None and problem.phase not in self.phases:
            return False
        if self.dtypes is not None and problem.dtype not in self.dtypes:
            return False
        if self.precisions is not None and problem.input_precision not in self.precisions:
            return False
        if self.require_unaligned and problem.aligned:
            return False
        return True

    def is_preferred(self, problem: DenseFFNProblem) -> bool:
        if not self.can_implement(problem):
            return False
        if problem.rows < self.min_rows:
            return False
        if self.max_rows is not None and problem.rows > self.max_rows:
            return False
        if problem.outputs < self.min_outputs or problem.inputs < self.min_inputs:
            return False
        if self.min_tiles > 0:
            tiles = _ceil_div(problem.rows, self.config.block_m) * _ceil_div(problem.outputs, self.config.block_n)
            if tiles < self.min_tiles:
                return False
        return True


@dataclass(frozen=True, slots=True)
class DenseFFNSchedule:
    generic: LaunchProfile[DenseFFNProblem, DenseFFNConfig]
    targets: tuple[TargetProfile[LaunchProfile[DenseFFNProblem, DenseFFNConfig]], ...] = ()

    @classmethod
    def from_deltas(
        cls,
        generic: LaunchProfile[DenseFFNProblem, DenseFFNConfig],
        deltas: tuple[TargetProfile[LaunchProfileDelta[DenseFFNProblem, DenseFFNConfig]], ...],
    ) -> DenseFFNSchedule:
        return cls(
            generic,
            tuple(TargetProfile(item.selector, apply_launch_delta(generic, item.value)) for item in deltas),
        )

    def select(self, problem: DenseFFNProblem, target: TargetDescriptor | None) -> DenseFFNConfig:
        profile = select_target_profile(self.generic, target=target, profiles=self.targets)
        return select_launch_config(problem, profile)
