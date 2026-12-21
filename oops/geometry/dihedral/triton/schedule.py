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

from oops.core import LaunchProfile, TargetDescriptor, select_launch_config
from oops.core._math import _ceil_div, _require_power_of_two
from oops.runtime.tiles import _require_num_warps


@dataclass(frozen=True, slots=True)
class IndexedSignedDihedralProblem:
    batches: int
    atoms: int
    edges: int
    dtype: torch.dtype
    with_gradient: bool = False
    backward: bool = False
    second_order: bool = False

    @property
    def total_edges(self) -> int:
        return self.batches * self.edges

    @property
    def is_cacheable(self) -> bool:
        return type(self.batches) is int and type(self.atoms) is int and type(self.edges) is int


@dataclass(frozen=True, slots=True)
class IndexedSignedDihedralConfig:
    block_edges: int = 128
    num_warps: int = 4
    coalesce: str | None = "uniform"

    def __post_init__(self) -> None:
        _require_power_of_two("indexed_signed_dihedral block_edges", self.block_edges)
        _require_num_warps("indexed_signed_dihedral num_warps", self.num_warps)
        if self.coalesce not in (None, "uniform", "repeated"):
            raise ValueError(
                f"indexed_signed_dihedral coalesce must be None, 'uniform', or 'repeated'; got {self.coalesce!r}"
            )


@dataclass(frozen=True, slots=True)
class IndexedSignedDihedralRule:
    config: IndexedSignedDihedralConfig
    min_total_edges: int = 0
    max_total_edges: int | None = None
    dtypes: tuple[torch.dtype, ...] | None = None
    with_gradient: bool | None = None
    backward: bool | None = None
    second_order: bool | None = None

    def can_implement(self, problem: IndexedSignedDihedralProblem) -> bool:
        if self.dtypes is not None and problem.dtype not in self.dtypes:
            return False
        if self.with_gradient is not None and problem.with_gradient is not self.with_gradient:
            return False
        if self.backward is not None and problem.backward is not self.backward:
            return False
        return self.second_order is None or problem.second_order is self.second_order

    def is_preferred(self, problem: IndexedSignedDihedralProblem) -> bool:
        if not self.can_implement(problem):
            return False
        if problem.total_edges < self.min_total_edges:
            return False
        return self.max_total_edges is None or problem.total_edges <= self.max_total_edges


@dataclass(frozen=True, slots=True)
class IndexedSignedDihedralPlan:
    problem: IndexedSignedDihedralProblem
    config: IndexedSignedDihedralConfig
    block_edges: int
    num_warps: int
    programs: int
    coalesce: str | None


@dataclass(frozen=True, slots=True, eq=False)
class IndexedSignedDihedralSchedule:
    profile: LaunchProfile[IndexedSignedDihedralProblem, IndexedSignedDihedralConfig]

    def resolve(
        self,
        problem: IndexedSignedDihedralProblem,
        *,
        target: TargetDescriptor | None = None,
    ) -> IndexedSignedDihedralPlan:
        del target
        if problem.is_cacheable and not torch.compiler.is_compiling():
            return _cached_resolve(self, problem)
        return _make_plan(self, problem)


def _make_plan(
    schedule: IndexedSignedDihedralSchedule,
    problem: IndexedSignedDihedralProblem,
) -> IndexedSignedDihedralPlan:
    config = select_launch_config(problem, schedule.profile)
    programs = _ceil_div(problem.total_edges, config.block_edges)
    coalesce: str | None = None
    if problem.backward:
        coalesce = "uniform" if (problem.dtype is torch.float64 and config.coalesce == "repeated") else config.coalesce
    return IndexedSignedDihedralPlan(
        problem=problem,
        config=config,
        block_edges=config.block_edges,
        num_warps=config.num_warps,
        programs=programs,
        coalesce=coalesce,
    )


_cached_resolve = lru_cache(maxsize=512)(_make_plan)
