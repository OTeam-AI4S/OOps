# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch

from oops.core.math import require_power_of_two
from oops.runtime.tiles import require_num_warps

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
    block_edges: int = 32
    grad_block_edges: int = 8
    block_cells: int = 128
    num_warps: int = 4
    spherical_harmonics: SphericalHarmonicsSchedule = SPHERICAL_HARMONICS_SCHEDULE
    grad_block_harmonics: int = 32

    def __post_init__(self) -> None:
        for name, value in (
            ("block_edges", self.block_edges),
            ("grad_block_edges", self.grad_block_edges),
            ("block_cells", self.block_cells),
            ("grad_block_harmonics", self.grad_block_harmonics),
        ):
            require_power_of_two(f"SE(3) basis {name}", value)
        require_num_warps("SE(3) basis num_warps", self.num_warps)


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
