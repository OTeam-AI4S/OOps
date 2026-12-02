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

from oops.core import (
    LaunchProfile,
    LaunchProfileDelta,
    TargetDescriptor,
    TargetProfile,
    select_launch_config,
    validate_positive_parameters,
)
from oops.core._math import _ceil_div, _require_power_of_two
from oops.runtime.tiles import _require_num_warps

_SUPPORTED_DTYPES = (torch.float32, torch.float64)
_DEFAULT_MULTIPROCESSORS = 80


@dataclass(frozen=True, slots=True)
class AffineGapAlignmentProblem:
    batches: int
    predicted_size: int
    reference_size: int
    work_dtype: torch.dtype

    def __post_init__(self) -> None:
        if self.batches < 0 or self.predicted_size < 0 or self.reference_size < 0:
            raise ValueError("affine_gap_alignment extents must be non-negative")
        if self.work_dtype not in _SUPPORTED_DTYPES:
            raise ValueError("affine_gap_alignment work_dtype must be float32 or float64")


@dataclass(frozen=True, slots=True)
class AffineGapAlignmentConfig:
    block_rows: int = 32
    block_columns: int = 32
    pipeline_programs_per_multiprocessor: int = 2
    max_programs_per_batch: int = 64
    workspace_bytes: int = 64 * 1024**2
    fill_num_warps: int = 1
    trace_num_warps: int = 1

    def __post_init__(self) -> None:
        _require_power_of_two("affine_gap_alignment block_rows", self.block_rows)
        _require_power_of_two("affine_gap_alignment block_columns", self.block_columns)
        if self.block_rows != 32 or self.block_columns != 32:
            raise ValueError("affine_gap_alignment single-warp sweep requires block_rows == 32 and block_columns == 32")
        validate_positive_parameters(
            pipeline_programs_per_multiprocessor=self.pipeline_programs_per_multiprocessor,
            max_programs_per_batch=self.max_programs_per_batch,
            workspace_bytes=self.workspace_bytes,
        )
        _require_num_warps("affine_gap_alignment fill_num_warps", self.fill_num_warps)
        _require_num_warps("affine_gap_alignment trace_num_warps", self.trace_num_warps)
        if self.fill_num_warps != 1:
            raise ValueError("affine_gap_alignment single-warp shuffle sweep requires fill_num_warps == 1")


@dataclass(frozen=True, slots=True)
class AffineGapAlignmentRule:
    config: AffineGapAlignmentConfig
    dtypes: tuple[torch.dtype, ...] | None = None
    min_batches: int = 0
    max_batches: int | None = None
    min_predicted_size: int = 0
    max_predicted_size: int | None = None
    min_reference_size: int = 0
    max_reference_size: int | None = None

    def can_implement(self, problem: AffineGapAlignmentProblem) -> bool:
        return self.dtypes is None or problem.work_dtype in self.dtypes

    def is_preferred(self, problem: AffineGapAlignmentProblem) -> bool:
        return (
            self.can_implement(problem)
            and problem.batches >= self.min_batches
            and (self.max_batches is None or problem.batches <= self.max_batches)
            and problem.predicted_size >= self.min_predicted_size
            and (self.max_predicted_size is None or problem.predicted_size <= self.max_predicted_size)
            and problem.reference_size >= self.min_reference_size
            and (self.max_reference_size is None or problem.reference_size <= self.max_reference_size)
        )


@dataclass(frozen=True, slots=True)
class AffineGapAlignmentPlan:
    problem: AffineGapAlignmentProblem
    config: AffineGapAlignmentConfig
    row_blocks: int
    column_blocks: int
    words_per_row: int
    edge_stride: int
    programs_per_batch: int
    batch_capacity: int
    multiprocessors: int


AffineGapAlignmentDeltas = tuple[
    TargetProfile[LaunchProfileDelta[AffineGapAlignmentProblem, AffineGapAlignmentConfig]],
    ...,
]


@dataclass(frozen=True, slots=True, eq=False)
class AffineGapAlignmentSchedule:
    profile: LaunchProfile[AffineGapAlignmentProblem, AffineGapAlignmentConfig]
    target_deltas: AffineGapAlignmentDeltas = ()

    def resolve(
        self,
        problem: AffineGapAlignmentProblem,
        *,
        target: TargetDescriptor | None = None,
    ) -> AffineGapAlignmentPlan:
        if not torch.compiler.is_compiling():
            return _cached_resolve(self, problem, target)
        return _resolve_plan(self, problem, target)


def _resolve_plan(
    schedule: AffineGapAlignmentSchedule,
    problem: AffineGapAlignmentProblem,
    target: TargetDescriptor | None,
) -> AffineGapAlignmentPlan:
    config = select_launch_config(problem, schedule.profile, target=target, target_deltas=schedule.target_deltas)
    return _make_plan(problem, config, target)


def _make_plan(
    problem: AffineGapAlignmentProblem,
    config: AffineGapAlignmentConfig,
    target: TargetDescriptor | None,
) -> AffineGapAlignmentPlan:
    multiprocessors = (
        target.resources.multiprocessor_count
        if target is not None and target.resources.multiprocessor_count is not None
        else _DEFAULT_MULTIPROCESSORS
    )
    row_blocks = _ceil_div(problem.predicted_size, config.block_rows)
    column_blocks = _ceil_div(problem.reference_size, config.block_columns)
    words_per_row = _ceil_div(problem.reference_size, 8)
    edge_stride = column_blocks * config.block_columns

    element_bytes = 8 if problem.work_dtype is torch.float64 else 4
    route_bytes = 4 * problem.predicted_size * words_per_row
    single_worker_edge_bytes = 2 * edge_stride * element_bytes if row_blocks > 1 else 0
    min_bytes_per_batch = max(1, route_bytes + single_worker_edge_bytes)
    estimated_batches = max(1, min(max(1, problem.batches), max(1, config.workspace_bytes // min_bytes_per_batch)))

    pipeline_budget = config.pipeline_programs_per_multiprocessor * multiprocessors
    if row_blocks <= 1 or estimated_batches >= pipeline_budget:
        programs_per_batch = 1
    else:
        programs_per_batch = min(
            row_blocks,
            config.max_programs_per_batch,
            max(1, pipeline_budget // estimated_batches),
        )

    auxiliary_bytes = single_worker_edge_bytes * programs_per_batch
    if programs_per_batch > 1:
        auxiliary_bytes += 4 * programs_per_batch
    bytes_per_batch = max(1, route_bytes + auxiliary_bytes)
    batch_capacity = max(1, min(estimated_batches, max(1, config.workspace_bytes // bytes_per_batch)))

    return AffineGapAlignmentPlan(
        problem=problem,
        config=config,
        row_blocks=row_blocks,
        column_blocks=column_blocks,
        words_per_row=words_per_row,
        edge_stride=edge_stride,
        programs_per_batch=programs_per_batch,
        batch_capacity=batch_capacity,
        multiprocessors=multiprocessors,
    )


_cached_resolve = lru_cache(maxsize=512)(_resolve_plan)
