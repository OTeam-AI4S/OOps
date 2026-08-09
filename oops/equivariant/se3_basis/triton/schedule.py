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

from oops.core._math import _require_power_of_two
from oops.runtime.tiles import _require_num_warps

from ...spherical_harmonics.triton.profiles import SPHERICAL_HARMONICS_SCHEDULE
from ...spherical_harmonics.triton.schedule import (
    SphericalHarmonicsPlan,
    SphericalHarmonicsProblem,
    SphericalHarmonicsSchedule,
)
from ..layout import BasisOutput, _basis_outputs


@dataclass(frozen=True, slots=True)
class SE3BasisProblem:
    edges: int
    max_degree: int
    use_pad_trick: bool
    fully_fused: bool
    dtype: torch.dtype

    def __post_init__(self) -> None:
        if self.edges <= 0:
            raise ValueError("SE(3) basis edges must be positive")
        if self.max_degree < 0:
            raise ValueError("SE(3) basis max_degree must be nonnegative")


@dataclass(frozen=True, slots=True)
class SE3BasisConfig:
    block_edges: int = 16
    grad_block_edges: int = 8
    block_cells: int = 32
    num_warps: int = 4
    spherical_harmonics: SphericalHarmonicsSchedule = SPHERICAL_HARMONICS_SCHEDULE

    def __post_init__(self) -> None:
        for name, value in (
            ("block_edges", self.block_edges),
            ("grad_block_edges", self.grad_block_edges),
            ("block_cells", self.block_cells),
        ):
            _require_power_of_two(f"SE(3) basis {name}", value)
        _require_num_warps("SE(3) basis num_warps", self.num_warps)


@dataclass(frozen=True, slots=True)
class SE3BasisPlan:
    problem: SE3BasisProblem
    outputs: tuple[BasisOutput, ...]
    spherical_plan: SphericalHarmonicsPlan
    config: SE3BasisConfig


@dataclass(frozen=True, slots=True)
class SE3BasisSchedule:
    config: SE3BasisConfig

    def resolve(self, problem: SE3BasisProblem, *, cache: bool = True) -> SE3BasisPlan:
        if not cache or torch.compiler.is_compiling():
            return _make_se3_basis_plan(problem, self.config)
        return _cached_se3_basis(problem, self.config)


@lru_cache(maxsize=1024)
def _cached_se3_basis(problem: SE3BasisProblem, config: SE3BasisConfig) -> SE3BasisPlan:
    return _make_se3_basis_plan(problem, config)


def _make_se3_basis_plan(problem: SE3BasisProblem, config: SE3BasisConfig) -> SE3BasisPlan:
    spherical_plan = config.spherical_harmonics.resolve(
        SphericalHarmonicsProblem(problem.edges, 2 * problem.max_degree, problem.dtype),
        cache=False,
    )
    return SE3BasisPlan(
        problem=problem,
        outputs=_basis_outputs(problem.max_degree, problem.use_pad_trick, problem.fully_fused),
        spherical_plan=spherical_plan,
        config=config,
    )
