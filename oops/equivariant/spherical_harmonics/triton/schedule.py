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

from oops.core._math import _ceil_div, _require_power_of_two
from oops.runtime.tiles import _require_num_warps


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
    block_vectors: int = 256
    num_warps: int = 4

    def __post_init__(self) -> None:
        _require_power_of_two("block_vectors", self.block_vectors)
        _require_num_warps("num_warps", self.num_warps)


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
        programs=_ceil_div(problem.num_vectors, config.block_vectors),
        coeffs=(problem.lmax + 1) * (problem.lmax + 1),
        block_vectors=config.block_vectors,
        num_warps=config.num_warps,
    )
