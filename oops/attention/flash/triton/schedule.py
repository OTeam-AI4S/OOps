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

from dataclasses import dataclass, replace
from enum import Enum
from functools import lru_cache
from typing import TypeAlias

import torch

from oops.core import (
    LaunchProfile,
    LaunchProfileDelta,
    TargetDescriptor,
    TargetProfile,
    select_launch_config,
    select_target_profile,
    target_delta_changes_config,
    validate_positive_parameters,
)
from oops.core._math import _ceil_div
from oops.runtime import COMPENSATED_FLOAT32_DOTS, CUDA_MAX_GRID_X, shared_memory_budget

from .problem import MIN_BLOCK_CHANNEL, AttentionLaunchContext, AttentionProblem

_PROFILED_HEAD_TILE = 256
_WIDE_FEATURE_TILE = 64
_WIDE_HALF_STAGE_PADDING = 8 << 10


def fit_block(default_block: int, block_channel: int, element_size: int, budget: int) -> int:
    return min(default_block, max(MIN_BLOCK_CHANNEL, budget // (block_channel * element_size)))


@dataclass(frozen=True, slots=True)
class AttentionStageRule:

    max_block_channel: int
    num_stages: int

    def __post_init__(self) -> None:
        validate_positive_parameters(
            max_block_channel=self.max_block_channel,
            num_stages=self.num_stages,
        )


@dataclass(frozen=True, slots=True)
class AttentionStagePolicy:

    rules: tuple[AttentionStageRule, ...]
    fallback: int

    def __post_init__(self) -> None:
        validate_positive_parameters(fallback=self.fallback)
        boundaries = tuple(rule.max_block_channel for rule in self.rules)
        if boundaries != tuple(sorted(set(boundaries))):
            raise ValueError("attention stage boundaries must be unique and strictly increasing")

    def resolve(self, block_channel: int) -> int:
        for rule in self.rules:
            if block_channel <= rule.max_block_channel:
                return rule.num_stages
        return self.fallback


@dataclass(frozen=True, slots=True)
class AttentionTileConfig:

    name: str
    block_query: int
    block_key: int | None
    num_warps: int
    stage_policy: AttentionStagePolicy
    query_budget_bytes: int | None = None
    key_budget_bytes: int | None = None
    wide_value_feature: int = 0

    def __post_init__(self) -> None:
        validate_positive_parameters(
            block_query=self.block_query,
            block_key=self.block_key,
            num_warps=self.num_warps,
            query_budget_bytes=self.query_budget_bytes,
            key_budget_bytes=self.key_budget_bytes,
        )

    def resolve(self, context: AttentionLaunchContext) -> ResolvedAttentionTile:
        block_channel = context.block_channel
        element_size = context.element_size
        block_query = (
            fit_block(self.block_query, block_channel, element_size, self.query_budget_bytes)
            if self.query_budget_bytes is not None
            else self.block_query
        )
        block_key = None
        if self.block_key is not None:
            block_key = (
                fit_block(self.block_key, block_channel, element_size, self.key_budget_bytes)
                if self.key_budget_bytes is not None
                else self.block_key
            )
        if block_channel > _PROFILED_HEAD_TILE:
            # Keep the resident head but minimize the sequence tiles beyond tuned profiles.
            block_query = MIN_BLOCK_CHANNEL
            if block_key is not None:
                block_key = MIN_BLOCK_CHANNEL
        return ResolvedAttentionTile(
            name=self.name,
            block_query=block_query,
            block_key=block_key,
            block_channel=block_channel,
            num_warps=max(self.num_warps, 4) if block_channel > _PROFILED_HEAD_TILE else self.num_warps,
            num_stages=self.stage_policy.resolve(block_channel),
            value_feature=self.wide_value_feature if block_channel > _PROFILED_HEAD_TILE else 0,
        )


@dataclass(frozen=True, slots=True)
class ResolvedAttentionTile:

    name: str
    block_query: int
    block_key: int | None
    block_channel: int
    num_warps: int
    num_stages: int
    value_feature: int = 0
    maxnreg: int | None = None


@dataclass(frozen=True, slots=True)
class AttentionLaunchRule:

    config: AttentionTileConfig
    min_query_length: int = 0
    max_query_length: int | None = None
    min_score_elements: int = 0
    min_heads: int = 0
    max_head_size: int | None = None
    min_block_channel: int = 0
    max_block_channel: int | None = None
    element_sizes: tuple[int, ...] | None = None
    mask_kinds: tuple[int, ...] | None = None
    has_mask: bool | None = None

    def is_preferred(self, context: AttentionLaunchContext) -> bool:
        if not self.can_implement(context):
            return False
        preferred = (
            (context.query_length >= self.min_query_length)
            & (context.score_elements >= self.min_score_elements)
            & (context.num_heads >= self.min_heads)
        )
        if self.max_query_length is not None:
            preferred = preferred & (context.query_length <= self.max_query_length)
        return preferred

    def can_implement(self, context: AttentionLaunchContext) -> bool:
        if self.max_head_size is not None and context.head_size > self.max_head_size:
            return False
        if context.block_channel < self.min_block_channel:
            return False
        if self.max_block_channel is not None and context.block_channel > self.max_block_channel:
            return False
        if self.element_sizes is not None and context.element_size not in self.element_sizes:
            return False
        if self.mask_kinds is not None and context.mask_kind not in self.mask_kinds:
            return False
        return self.has_mask is None or context.has_mask is self.has_mask


_Profile: TypeAlias = LaunchProfile[AttentionLaunchContext, AttentionTileConfig]
_TargetDelta: TypeAlias = TargetProfile[LaunchProfileDelta[AttentionLaunchContext, AttentionTileConfig]]


class AttentionPhase(Enum):

    FORWARD = "forward"
    BACKWARD_PREPROCESS = "backward_preprocess"
    BACKWARD_QUERY = "backward_query"
    BACKWARD_KEY_VALUE = "backward_key_value"
    GRAD_BIAS = "grad_bias"


@dataclass(frozen=True, slots=True)
class AttentionPhaseProfile:

    generic: _Profile
    target_deltas: tuple[_TargetDelta, ...] = ()


@dataclass(frozen=True, slots=True)
class AttentionLaunchPlan:

    phase: AttentionPhase
    work_shape: tuple[int, ...]
    block_shape: tuple[int, ...]
    tile: ResolvedAttentionTile

    @property
    def grid(self) -> tuple[int, ...]:
        return tuple(_ceil_div(extent, block) for extent, block in zip(self.work_shape, self.block_shape, strict=True))


@dataclass(frozen=True, slots=True, eq=False)
class AttentionScheduleCatalog:

    forward: AttentionPhaseProfile
    backward_preprocess: AttentionPhaseProfile
    backward_query: AttentionPhaseProfile
    backward_query_tf32x3: AttentionPhaseProfile
    backward_key_value: AttentionPhaseProfile
    backward_key_value_tf32x3: AttentionPhaseProfile
    grad_bias: AttentionPhaseProfile
    wide_tf32x3_maxnreg: tuple[TargetProfile[int | None], ...] = ()
    streamed_token_steps: tuple[TargetProfile[int | None], ...] = ()

    def resolve(
        self,
        problem: AttentionProblem,
        phase: AttentionPhase,
        *,
        precision: str,
        target: TargetDescriptor | None = None,
    ) -> AttentionLaunchPlan:
        if not torch.compiler.is_compiling():
            return _cached_resolve(
                self,
                problem.context,
                problem.batch_size,
                problem.num_groups,
                phase,
                precision,
                target,
            )
        return _resolve(
            self,
            problem.context,
            problem.batch_size,
            problem.num_groups,
            phase,
            precision,
            target,
        )

    def target_changes_plan(
        self,
        problem: AttentionProblem,
        phases: tuple[AttentionPhase, ...],
        *,
        precision: str,
    ) -> bool:
        if not torch.compiler.is_compiling():
            return _cached_target_changes_plan(self, problem.context, phases, precision)
        return _target_changes_plan(self, problem.context, phases, precision)

    def _profile(self, phase: AttentionPhase, precision: str) -> AttentionPhaseProfile:
        if phase is AttentionPhase.FORWARD:
            return self.forward
        if phase is AttentionPhase.BACKWARD_PREPROCESS:
            return self.backward_preprocess
        if phase is AttentionPhase.BACKWARD_QUERY:
            return self.backward_query_tf32x3 if precision in COMPENSATED_FLOAT32_DOTS else self.backward_query
        if phase is AttentionPhase.BACKWARD_KEY_VALUE:
            return self.backward_key_value_tf32x3 if precision in COMPENSATED_FLOAT32_DOTS else self.backward_key_value
        if phase is AttentionPhase.GRAD_BIAS:
            return self.grad_bias
        raise ValueError(f"unknown attention phase: {phase}")


@dataclass(frozen=True, slots=True)
class SegmentedAttentionProblem:

    num_samples: int
    total_positions: int
    num_heads: int
    head_size: int
    dtype: torch.dtype
    element_size: int
    mask_kind: int
    input_precision: str

    def __post_init__(self) -> None:
        validate_positive_parameters(
            num_samples=self.num_samples,
            total_positions=self.total_positions,
            num_heads=self.num_heads,
            head_size=self.head_size,
            element_size=self.element_size,
        )

    @property
    def launch_context(self) -> AttentionLaunchContext:
        return AttentionLaunchContext(
            num_heads=self.num_heads,
            query_length=1,
            key_length=1,
            head_size=self.head_size,
            mask_kind=self.mask_kind,
            element_size=self.element_size,
        )


@dataclass(frozen=True, slots=True)
class SegmentedAttentionConfig:

    tile: AttentionTileConfig
    programs_per_multiprocessor: int

    def __post_init__(self) -> None:
        validate_positive_parameters(programs_per_multiprocessor=self.programs_per_multiprocessor)


@dataclass(frozen=True, slots=True)
class SegmentedAttentionRule:

    config: SegmentedAttentionConfig
    dtypes: tuple[torch.dtype, ...]

    def can_implement(self, problem: SegmentedAttentionProblem) -> bool:
        return problem.dtype in self.dtypes

    def is_preferred(self, problem: SegmentedAttentionProblem) -> bool:
        return self.can_implement(problem)


@dataclass(frozen=True, slots=True)
class SegmentedAttentionPlan:

    phase: AttentionPhase
    grid: tuple[int]
    tile: ResolvedAttentionTile

    def grid_fits(self) -> bool:
        return 0 < self.grid[0] <= CUDA_MAX_GRID_X


_SegmentedProfile: TypeAlias = LaunchProfile[SegmentedAttentionProblem, SegmentedAttentionConfig]
_SegmentedTargetDelta: TypeAlias = TargetProfile[
    LaunchProfileDelta[SegmentedAttentionProblem, SegmentedAttentionConfig]
]


@dataclass(frozen=True, slots=True)
class SegmentedAttentionPhaseProfile:

    generic: _SegmentedProfile
    target_deltas: tuple[_SegmentedTargetDelta, ...] = ()


@dataclass(frozen=True, slots=True, eq=False)
class SegmentedAttentionScheduleCatalog:

    forward: SegmentedAttentionPhaseProfile
    backward_preprocess: SegmentedAttentionPhaseProfile
    backward_query: SegmentedAttentionPhaseProfile
    backward_key_value: SegmentedAttentionPhaseProfile
    backward_key_value_tf32x3: SegmentedAttentionPhaseProfile
    grad_bias: SegmentedAttentionPhaseProfile

    def resolve(
        self,
        problem: SegmentedAttentionProblem,
        phase: AttentionPhase,
        *,
        target: TargetDescriptor,
    ) -> SegmentedAttentionPlan:
        profile = self._profile(phase, problem.input_precision)
        config = select_launch_config(problem, profile.generic, target=target, target_deltas=profile.target_deltas)
        multiprocessors = target.resources.multiprocessor_count
        if multiprocessors is None:
            raise ValueError("segmented attention requires a target multiprocessor count")
        num_programs = multiprocessors * config.programs_per_multiprocessor
        context = problem.launch_context
        plan = SegmentedAttentionPlan(
            phase=phase,
            grid=(num_programs,),
            tile=_fit_feature_tile(config.tile.resolve(context), context, phase, target),
        )
        if not plan.grid_fits():
            raise ValueError(f"segmented attention has no launchable {phase.value} plan")
        return plan

    def _profile(self, phase: AttentionPhase, precision: str) -> SegmentedAttentionPhaseProfile:
        if phase is AttentionPhase.FORWARD:
            return self.forward
        if phase is AttentionPhase.BACKWARD_PREPROCESS:
            return self.backward_preprocess
        if phase is AttentionPhase.BACKWARD_QUERY:
            return self.backward_query
        if phase is AttentionPhase.BACKWARD_KEY_VALUE:
            return self.backward_key_value_tf32x3 if precision in COMPENSATED_FLOAT32_DOTS else self.backward_key_value
        if phase is AttentionPhase.GRAD_BIAS:
            return self.grad_bias
        raise ValueError(f"unknown segmented attention phase: {phase}")


def _resolve(
    catalog: AttentionScheduleCatalog,
    context: AttentionLaunchContext,
    batch_size: int,
    num_groups: int,
    phase: AttentionPhase,
    precision: str,
    target: TargetDescriptor | None,
) -> AttentionLaunchPlan:
    profile = catalog._profile(phase, precision)
    tile = _fit_feature_tile(
        select_launch_config(context, profile.generic, target=target, target_deltas=profile.target_deltas).resolve(
            context
        ),
        context,
        phase,
        target,
    )
    if tile.block_channel < context.block_channel:
        token_step = select_target_profile(None, target=target, profiles=catalog.streamed_token_steps)
        if token_step is not None:
            if phase in (AttentionPhase.FORWARD, AttentionPhase.BACKWARD_QUERY):
                tile = replace(tile, block_key=token_step)
            elif phase is AttentionPhase.BACKWARD_KEY_VALUE:
                tile = replace(tile, block_query=token_step)
        if precision in COMPENSATED_FLOAT32_DOTS:
            maxnreg = select_target_profile(None, target=target, profiles=catalog.wide_tf32x3_maxnreg)
            tile = replace(tile, maxnreg=maxnreg)
    return _make_plan(context, batch_size, num_groups, phase, tile)


def _fit_feature_tile(
    tile: ResolvedAttentionTile, context: AttentionLaunchContext, phase: AttentionPhase, target: TargetDescriptor | None
) -> ResolvedAttentionTile:
    if tile.block_channel <= _PROFILED_HEAD_TILE:
        return tile
    tile_rows = tile.block_query + (tile.block_key or tile.block_query)
    # The adjoint contractions can stage both the half and widened MMA operands.
    bytes_per_element = 6 if phase in (AttentionPhase.BACKWARD_QUERY, AttentionPhase.BACKWARD_KEY_VALUE) else 4
    resident_bytes = bytes_per_element * tile_rows * tile.block_channel * tile.num_stages + _WIDE_HALF_STAGE_PADDING
    if (
        context.element_size == 2
        and target is not None
        and target.resources.shared_memory_per_block is not None
        and resident_bytes <= shared_memory_budget(target)
    ):
        return replace(tile, num_warps=max(tile.num_warps, 8))
    return replace(tile, block_channel=_WIDE_FEATURE_TILE)


@lru_cache(maxsize=4096)
def _cached_resolve(
    catalog: AttentionScheduleCatalog,
    context: AttentionLaunchContext,
    batch_size: int,
    num_groups: int,
    phase: AttentionPhase,
    precision: str,
    target: TargetDescriptor | None,
) -> AttentionLaunchPlan:
    return _resolve(catalog, context, batch_size, num_groups, phase, precision, target)


def _target_changes_plan(
    catalog: AttentionScheduleCatalog,
    context: AttentionLaunchContext,
    phases: tuple[AttentionPhase, ...],
    precision: str,
) -> bool:
    if context.block_channel > _PROFILED_HEAD_TILE and (
        context.element_size == 2
        or catalog.streamed_token_steps
        or (catalog.wide_tf32x3_maxnreg and precision in COMPENSATED_FLOAT32_DOTS)
    ):
        return True
    return any(
        target_delta_changes_config(
            context,
            phase_profile.generic,
            phase_profile.target_deltas,
        )
        for phase_profile in (catalog._profile(phase, precision) for phase in phases)
    )


@lru_cache(maxsize=4096)
def _cached_target_changes_plan(
    catalog: AttentionScheduleCatalog,
    context: AttentionLaunchContext,
    phases: tuple[AttentionPhase, ...],
    precision: str,
) -> bool:
    return _target_changes_plan(catalog, context, phases, precision)


def _make_plan(
    context: AttentionLaunchContext,
    batch_size: int,
    num_groups: int,
    phase: AttentionPhase,
    tile: ResolvedAttentionTile,
) -> AttentionLaunchPlan:
    work_shape: tuple[int, ...]
    block_shape: tuple[int, ...]
    if phase is AttentionPhase.BACKWARD_KEY_VALUE:
        assert tile.block_key is not None
        work_shape = (batch_size * num_groups * context.num_heads, context.key_length)
        block_shape = (1, tile.block_key)
    elif phase is AttentionPhase.GRAD_BIAS:
        assert tile.block_key is not None
        work_shape = (batch_size * context.num_heads, context.query_length, context.key_length)
        block_shape = (1, tile.block_query, tile.block_key)
    else:
        work_shape = (batch_size * num_groups * context.num_heads, context.query_length)
        block_shape = (1, tile.block_query)
    return AttentionLaunchPlan(phase=phase, work_shape=work_shape, block_shape=block_shape, tile=tile)
