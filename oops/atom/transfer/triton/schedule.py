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

import torch

from oops.core import (
    LaunchProfile,
    LaunchProfileDelta,
    TargetDescriptor,
    TargetProfile,
    select_launch_config,
    target_delta_changes_config,
    validate_positive_parameters,
)
from oops.core._math import _next_power_of_two, _require_power_of_two
from oops.runtime.tiles import _require_num_warps


@dataclass(frozen=True, slots=True)
class IndexedTransferProblem:
    rows: int
    atoms: int
    tokens: int
    channels: int
    dtype: torch.dtype
    has_mask: bool
    normalize: bool
    backward: bool
    nested: bool

    def __post_init__(self) -> None:
        validate_positive_parameters(
            rows=self.rows,
            atoms=self.atoms,
            tokens=self.tokens,
            channels=self.channels,
        )


@dataclass(frozen=True, slots=True)
class IndexedTransferConfig:
    block_channels: int = 64
    block_atoms: int = 64
    mask_vjp_block_atoms: int = 16
    gather_block_atoms: int = 16
    num_warps: int = 4

    def __post_init__(self) -> None:
        for name, value in (
            ("indexed_transfer block_channels", self.block_channels),
            ("indexed_transfer block_atoms", self.block_atoms),
            ("indexed_transfer mask_vjp_block_atoms", self.mask_vjp_block_atoms),
            ("indexed_transfer gather_block_atoms", self.gather_block_atoms),
        ):
            _require_power_of_two(name, value)
        if max(self.block_atoms, self.mask_vjp_block_atoms, self.gather_block_atoms) * self.block_channels > 1 << 20:
            raise ValueError("indexed_transfer tile exceeds Triton's block-tensor element limit")
        _require_num_warps("indexed_transfer num_warps", self.num_warps)


@dataclass(frozen=True, slots=True)
class IndexedTransferRule:
    config: IndexedTransferConfig
    min_channels: int = 1
    min_atoms_per_token: int = 1
    dtypes: tuple[torch.dtype, ...] | None = None
    unnormalized_only: bool = False

    def can_implement(self, problem: IndexedTransferProblem) -> bool:
        if self.dtypes is not None and problem.dtype not in self.dtypes:
            return False
        if self.unnormalized_only and problem.normalize:
            return False
        return True

    def is_preferred(self, problem: IndexedTransferProblem) -> bool:
        if not self.can_implement(problem):
            return False
        if problem.channels < self.min_channels:
            return False
        avg_atoms = max(1, problem.atoms // max(1, problem.tokens))
        return avg_atoms >= self.min_atoms_per_token


@dataclass(frozen=True, slots=True)
class IndexedTransferSchedule:
    generic: LaunchProfile[IndexedTransferProblem, IndexedTransferConfig]
    target_deltas: tuple[
        TargetProfile[LaunchProfileDelta[IndexedTransferProblem, IndexedTransferConfig]],
        ...,
    ] = ()

    def resolve(
        self,
        problem: IndexedTransferProblem,
        *,
        target: TargetDescriptor | None = None,
    ) -> IndexedTransferConfig:
        return select_launch_config(problem, self.generic, target=target, target_deltas=self.target_deltas)

    def target_changes_config(self, problem: IndexedTransferProblem) -> bool:
        return target_delta_changes_config(problem, self.generic, self.target_deltas)


@dataclass(frozen=True, slots=True)
class AssignmentContractProblem:
    batches: int
    m: int
    n: int
    k: int
    repeats: int
    dtype: torch.dtype

    def __post_init__(self) -> None:
        validate_positive_parameters(
            batches=self.batches,
            m=self.m,
            n=self.n,
            k=self.k,
            repeats=self.repeats,
        )


@dataclass(frozen=True, slots=True)
class AssignmentContractConfig:
    block_m: int = 64
    block_n: int = 64
    block_k: int = 32
    num_warps: int = 4
    num_stages: int = 3

    def __post_init__(self) -> None:
        for name, value in (
            ("assignment_contract block_m", self.block_m),
            ("assignment_contract block_n", self.block_n),
            ("assignment_contract block_k", self.block_k),
        ):
            _require_power_of_two(name, value)
        _require_num_warps("assignment_contract num_warps", self.num_warps)
        validate_positive_parameters(num_stages=self.num_stages)


@dataclass(frozen=True, slots=True)
class AssignmentContractRule:
    config: AssignmentContractConfig
    min_m: int = 1
    max_m: int | None = None
    min_n: int = 1
    max_n: int | None = None
    min_k: int = 1
    dtypes: tuple[torch.dtype, ...] | None = None

    def can_implement(self, problem: AssignmentContractProblem) -> bool:
        return self.dtypes is None or problem.dtype in self.dtypes

    def is_preferred(self, problem: AssignmentContractProblem) -> bool:
        if not self.can_implement(problem):
            return False
        if problem.m < self.min_m or (self.max_m is not None and problem.m > self.max_m):
            return False
        if problem.n < self.min_n or (self.max_n is not None and problem.n > self.max_n):
            return False
        return problem.k >= self.min_k


@dataclass(frozen=True, slots=True)
class AssignmentContractSchedule:
    generic: LaunchProfile[AssignmentContractProblem, AssignmentContractConfig]
    target_deltas: tuple[
        TargetProfile[LaunchProfileDelta[AssignmentContractProblem, AssignmentContractConfig]],
        ...,
    ] = ()

    def resolve(
        self,
        problem: AssignmentContractProblem,
        *,
        target: TargetDescriptor | None = None,
    ) -> AssignmentContractConfig:
        return select_launch_config(problem, self.generic, target=target, target_deltas=self.target_deltas)

    def target_changes_config(self, problem: AssignmentContractProblem) -> bool:
        return target_delta_changes_config(problem, self.generic, self.target_deltas)


def launch_channel_block(channels: int, capacity: int) -> int:
    if torch.compiler.is_compiling() or isinstance(channels, torch.SymInt):
        return capacity
    return min(capacity, max(16, _next_power_of_two(max(1, channels))))
