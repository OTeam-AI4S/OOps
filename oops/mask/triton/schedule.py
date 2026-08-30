# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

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
from oops.core.math import ceil_div, require_power_of_two
from oops.runtime.tiles import require_num_warps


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
        require_power_of_two("msa_mask block_rows", self.block_rows)
        require_power_of_two("msa_mask block_tokens", self.block_tokens)
        require_num_warps("msa_mask num_warps", self.num_warps)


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
    block_rows: int = 8
    block_cols: int = 128
    num_warps: int = 4

    def __post_init__(self) -> None:
        require_power_of_two("pair_mask block_rows", self.block_rows)
        require_power_of_two("pair_mask block_cols", self.block_cols)
        require_num_warps("pair_mask num_warps", self.num_warps)

    def tiles(self, n: int) -> int:
        return ceil_div(n, self.block_rows) * ceil_div(n, self.block_cols)


@dataclass(frozen=True, slots=True)
class PairMaskRule:
    config: PairMaskConfig
    min_pairs: int = 1
    token_multiple: int = 1
    dtypes: tuple[torch.dtype, ...] | None = None

    def __post_init__(self) -> None:
        validate_positive_parameters(token_multiple=self.token_multiple)

    def can_implement(self, problem: PairMaskProblem) -> bool:
        return self.dtypes is None or problem.dtype in self.dtypes

    def is_preferred(self, problem: PairMaskProblem) -> bool:
        return (
            self.can_implement(problem)
            and problem.total_pairs >= self.min_pairs
            and problem.max_tokens % self.token_multiple == 0
        )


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
