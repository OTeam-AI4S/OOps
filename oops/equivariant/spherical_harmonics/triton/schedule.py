# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch

from oops.core.math import ceil_div, require_power_of_two
from oops.runtime.tiles import require_num_warps


@dataclass(frozen=True, slots=True)
class SphericalHarmonicsProblem:
    num_vectors: int
    lmax: int
    dtype: torch.dtype

    def __post_init__(self) -> None:
        if self.num_vectors < 0:
            raise ValueError("spherical harmonics vector count must be nonnegative")
        if self.lmax < 0:
            raise ValueError("spherical harmonics lmax must be nonnegative")


@dataclass(frozen=True, slots=True)
class SphericalHarmonicsConfig:
    block_vectors: int = 128
    num_warps: int = 4

    def __post_init__(self) -> None:
        require_power_of_two("block_vectors", self.block_vectors)
        require_num_warps("num_warps", self.num_warps)


@dataclass(frozen=True, slots=True)
class SphericalHarmonicsPlan:
    programs: int
    coeffs: int
    block_vectors: int
    num_warps: int


@dataclass(frozen=True, slots=True)
class SphericalHarmonicsSchedule:
    config: SphericalHarmonicsConfig

    def resolve(self, problem: SphericalHarmonicsProblem, *, cache: bool = True) -> SphericalHarmonicsPlan:
        if not cache or torch.compiler.is_compiling():
            return _make_spherical_harmonics_plan(problem, self.config)
        return _cached_spherical_harmonics(problem, self.config)


@lru_cache(maxsize=1024)
def _cached_spherical_harmonics(
    problem: SphericalHarmonicsProblem,
    config: SphericalHarmonicsConfig,
) -> SphericalHarmonicsPlan:
    return _make_spherical_harmonics_plan(problem, config)


def _make_spherical_harmonics_plan(
    problem: SphericalHarmonicsProblem,
    config: SphericalHarmonicsConfig,
) -> SphericalHarmonicsPlan:
    return SphericalHarmonicsPlan(
        programs=ceil_div(problem.num_vectors, config.block_vectors),
        coeffs=(problem.lmax + 1) * (problem.lmax + 1),
        block_vectors=config.block_vectors,
        num_warps=config.num_warps,
    )
