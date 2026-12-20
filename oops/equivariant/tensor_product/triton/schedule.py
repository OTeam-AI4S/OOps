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
from functools import lru_cache

import torch

from oops.core import LaunchProfile, select_launch_config, validate_positive_parameters
from oops.core._math import _require_power_of_two
from oops.runtime import is_compiling
from oops.runtime.tiles import _require_num_warps


@dataclass(frozen=True, slots=True)
class TensorProductConfig:
    block_output: int = 32
    block_k: int = 64
    block_dim: int = 16
    fragment_edges: int = 64
    forward_num_warps: int = 4
    backward_num_warps: int = 4

    def __post_init__(self) -> None:
        validate_positive_parameters(
            block_output=self.block_output,
            block_k=self.block_k,
            block_dim=self.block_dim,
            fragment_edges=self.fragment_edges,
            forward_num_warps=self.forward_num_warps,
            backward_num_warps=self.backward_num_warps,
        )
        for name, value in (
            ("block_output", self.block_output),
            ("block_k", self.block_k),
            ("block_dim", self.block_dim),
            ("fragment_edges", self.fragment_edges),
        ):
            _require_power_of_two(f"weighted tensor-product {name}", value)
        for value in (self.forward_num_warps, self.backward_num_warps):
            _require_num_warps("weighted tensor-product num_warps", value)


@dataclass(frozen=True, slots=True)
class WeightedTensorProductProblem:
    edges: int
    channels_in: int
    dim_in: int
    num_basis: int
    dim_out: int
    channels_out: int
    out_segments: int
    dtype: torch.dtype


@dataclass(frozen=True, slots=True)
class WeightedTensorProductRule:
    config: TensorProductConfig
    max_reduction: int | None = None
    max_output: int | None = None

    def can_implement(self, problem: WeightedTensorProductProblem) -> bool:
        del problem
        return True

    def is_preferred(self, problem: WeightedTensorProductProblem) -> bool:
        if self.max_output is not None and problem.channels_out > self.max_output:
            return False
        if self.max_reduction is not None and (problem.channels_in * problem.num_basis) > self.max_reduction:
            return False
        return True


@dataclass(frozen=True, slots=True)
class WeightedTensorProductPlan:
    problem: WeightedTensorProductProblem
    config: TensorProductConfig
    input_precision: str


@dataclass(frozen=True, slots=True)
class WeightedTensorProductSchedule:
    profile: LaunchProfile[WeightedTensorProductProblem, TensorProductConfig]

    def select_config(self, problem: WeightedTensorProductProblem) -> TensorProductConfig:
        if is_compiling():
            return select_launch_config(problem, self.profile)
        return _select_cached_weighted_config(
            self.profile,
            problem.channels_in,
            problem.num_basis,
            problem.channels_out,
        )

    def resolve(self, problem: WeightedTensorProductProblem, input_precision: str) -> WeightedTensorProductPlan:
        return WeightedTensorProductPlan(
            problem=problem,
            config=self.select_config(problem),
            input_precision=input_precision,
        )


@lru_cache(maxsize=512)
def _select_cached_weighted_config(
    profile: LaunchProfile[WeightedTensorProductProblem, TensorProductConfig],
    channels_in: int,
    num_basis: int,
    channels_out: int,
) -> TensorProductConfig:
    problem = WeightedTensorProductProblem(
        edges=1,
        channels_in=channels_in,
        dim_in=1,
        num_basis=num_basis,
        dim_out=1,
        channels_out=channels_out,
        out_segments=1,
        dtype=torch.float32,
    )
    return select_launch_config(problem, profile)
