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
from oops.core._math import _require_power_of_two
from oops.runtime.tiles import _require_num_warps


@dataclass(frozen=True, slots=True)
class MsaMaskProblem:
    max_rows: int
    max_tokens: int
    total_tokens: int
    dtype: torch.dtype

    def __post_init__(self) -> None:
        validate_positive_parameters(
            max_rows=self.max_rows,
            max_tokens=self.max_tokens,
            total_tokens=self.total_tokens,
        )


@dataclass(frozen=True, slots=True)
class MsaMaskConfig:
    block_rows: int = 128
    block_tokens: int = 64
    num_warps: int = 4

    def __post_init__(self) -> None:
        _require_power_of_two("msa_mask block_rows", self.block_rows)
        _require_power_of_two("msa_mask block_tokens", self.block_tokens)
        _require_num_warps("msa_mask num_warps", self.num_warps)


@dataclass(frozen=True, slots=True)
class MsaMaskRule:
    config: MsaMaskConfig
    min_rows: int = 1
    min_tokens: int = 1
    dtypes: tuple[torch.dtype, ...] | None = None

    def can_implement(self, problem: MsaMaskProblem) -> bool:
        return self.dtypes is None or problem.dtype in self.dtypes

    def is_preferred(self, problem: MsaMaskProblem) -> bool:
        return (
            self.can_implement(problem) and problem.max_rows >= self.min_rows and problem.max_tokens >= self.min_tokens
        )


@dataclass(frozen=True, slots=True)
class PairMaskProblem:
    max_tokens: int
    total_pairs: int
    dtype: torch.dtype

    def __post_init__(self) -> None:
        validate_positive_parameters(max_tokens=self.max_tokens, total_pairs=self.total_pairs)


@dataclass(frozen=True, slots=True)
class PairMaskConfig:
    block_pairs: int = 1024
    num_warps: int = 4

    def __post_init__(self) -> None:
        _require_power_of_two("pair_mask block_pairs", self.block_pairs)
        _require_num_warps("pair_mask num_warps", self.num_warps)


@dataclass(frozen=True, slots=True)
class PairMaskRule:
    config: PairMaskConfig
    min_pairs: int = 1
    dtypes: tuple[torch.dtype, ...] | None = None

    def can_implement(self, problem: PairMaskProblem) -> bool:
        return self.dtypes is None or problem.dtype in self.dtypes

    def is_preferred(self, problem: PairMaskProblem) -> bool:
        return self.can_implement(problem) and problem.total_pairs >= self.min_pairs


@dataclass(frozen=True, slots=True)
class MsaMaskSchedule:
    generic: LaunchProfile[MsaMaskProblem, MsaMaskConfig]
    target_deltas: tuple[TargetProfile[LaunchProfileDelta[MsaMaskProblem, MsaMaskConfig]], ...] = ()

    def resolve(self, problem: MsaMaskProblem, *, target: TargetDescriptor | None = None) -> MsaMaskConfig:
        return select_launch_config(problem, self.generic, target=target, target_deltas=self.target_deltas)

    def target_changes_config(self, problem: MsaMaskProblem) -> bool:
        return target_delta_changes_config(problem, self.generic, self.target_deltas)


@dataclass(frozen=True, slots=True)
class PairMaskSchedule:
    generic: LaunchProfile[PairMaskProblem, PairMaskConfig]
    target_deltas: tuple[TargetProfile[LaunchProfileDelta[PairMaskProblem, PairMaskConfig]], ...] = ()

    def resolve(self, problem: PairMaskProblem, *, target: TargetDescriptor | None = None) -> PairMaskConfig:
        return select_launch_config(problem, self.generic, target=target, target_deltas=self.target_deltas)

    def target_changes_config(self, problem: PairMaskProblem) -> bool:
        return target_delta_changes_config(problem, self.generic, self.target_deltas)
