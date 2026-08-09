# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import Generic, TypeVar

import torch

from oops.core import (
    LaunchProfile,
    LaunchProfileDelta,
    TargetDescriptor,
    TargetProfile,
    select_launch_config,
    validate_positive_parameters,
)
from oops.core.math import next_power_of_two
from oops.runtime import MIN_DOT_BLOCK, dot_tile_shared_bytes, halved_dot_blocks
from oops.runtime.tiles import require_dot_block

_ProblemT = TypeVar("_ProblemT")
_ConfigT = TypeVar("_ConfigT")


class TriangleMultiplicationPhase(Enum):

    PROJECTION_FORWARD = "projection_forward"
    PROJECTION_BACKWARD = "projection_backward"
    OUTPUT_FORWARD = "output_forward"
    OUTPUT_BACKWARD = "output_backward"
    GRAD_PAIR = "grad_pair"
    WEIGHT_BACKWARD = "weight_backward"
    LAYER_NORM_FORWARD = "layer_norm_forward"
    LAYER_NORM_BACKWARD = "layer_norm_backward"
    CONTRACTION_FORWARD = "contraction_forward"
    CONTRACTION_BACKWARD = "contraction_backward"
    COLUMN_SUM = "column_sum"
    PARTIAL_REDUCTION = "partial_reduction"


@dataclass(frozen=True, slots=True)
class TriangleGemmProblem:
    num_rows: int
    out_channels: int
    reduction_channels: int
    dtype: torch.dtype
    pair_size: int = 16
    hidden_width: int = 16


@dataclass(frozen=True, slots=True)
class GemmTile:

    block_rows: int
    block_channels: int
    block_reduction: int
    num_warps: int
    num_stages: int
    share_activation: bool = False
    group_rows: int = 1
    workspace: ProjectionWorkspace | None = None

    def __post_init__(self) -> None:
        validate_positive_parameters(
            num_warps=self.num_warps,
            num_stages=self.num_stages,
            group_rows=self.group_rows,
        )
        require_dot_block("block_rows", self.block_rows)
        require_dot_block("block_channels", self.block_channels)
        require_dot_block("block_reduction", self.block_reduction)

    def fit(self, element_size: int, shared_memory_bytes: int, *, operands: int = 2) -> GemmTile | None:
        for block_rows in halved_dot_blocks(self.block_rows):
            staged = _tile_bytes(
                block_rows, self.block_reduction, self.block_channels, element_size, self.num_stages, operands
            )
            if staged <= shared_memory_bytes:
                return self if block_rows == self.block_rows else replace(self, block_rows=block_rows)
        return None


@dataclass(frozen=True, slots=True)
class ProjectionWorkspace:
    max_plane_bytes: int
    slices: int
    alignment: int
    adjoint: GemmTile

    def __post_init__(self) -> None:
        validate_positive_parameters(max_plane_bytes=self.max_plane_bytes, slices=self.slices, alignment=self.alignment)

    def rows(self, row_bytes: int) -> int:
        return max(1, self.max_plane_bytes // row_bytes)

    def tokens(self, length: int, row_bytes: int) -> int:
        step = min((length + self.slices - 1) // self.slices, self.rows(row_bytes))
        return step if step < self.alignment else step // self.alignment * self.alignment


@dataclass(frozen=True, slots=True)
class TriangleGemmRule(Generic[_ConfigT]):
    config: _ConfigT
    dtypes: tuple[torch.dtype, ...] | None = None
    pair_width: int | None = None
    hidden_width: int | None = None
    min_rows: int = 0
    max_rows: int | None = None
    min_out_channels: int = 0
    max_out_channels: int | None = None
    aligned_channels: int | None = None
    unaligned_input_channels: int | None = None

    def can_implement(self, problem: TriangleGemmProblem) -> bool:
        return (
            (self.dtypes is None or problem.dtype in self.dtypes)
            and (self.pair_width is None or _full_width(problem.pair_size) == self.pair_width)
            and (self.hidden_width is None or problem.hidden_width == self.hidden_width)
            and problem.out_channels >= self.min_out_channels
            and (self.max_out_channels is None or problem.out_channels <= self.max_out_channels)
        )

    def is_preferred(self, problem: TriangleGemmProblem) -> bool:
        return (
            self.can_implement(problem)
            and (self.unaligned_input_channels is None or problem.pair_size % self.unaligned_input_channels != 0)
            and (
                self.aligned_channels is None
                or (
                    problem.out_channels % self.aligned_channels == 0
                    and problem.reduction_channels % self.aligned_channels == 0
                )
            )
            and problem.num_rows >= self.min_rows
            and (self.max_rows is None or problem.num_rows <= self.max_rows)
        )


@dataclass(frozen=True, slots=True)
class TriangleContractionProblem:
    num_matrices: int
    tokens: int
    total_positions: int
    dtype: torch.dtype
    segmented: bool = False


@dataclass(frozen=True, slots=True)
class ContractionTile:

    block_rows: int
    block_columns: int
    block_reduction: int
    programs_per_multiprocessor: int
    num_warps: int
    num_stages: int

    def __post_init__(self) -> None:
        validate_positive_parameters(
            programs_per_multiprocessor=self.programs_per_multiprocessor,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
        )
        require_dot_block("block_rows", self.block_rows)
        require_dot_block("block_columns", self.block_columns)
        require_dot_block("block_reduction", self.block_reduction)

    def fit(self, element_size: int, shared_memory_bytes: int) -> ContractionTile | None:
        for block_rows in halved_dot_blocks(self.block_rows):
            staged = _tile_bytes(block_rows, self.block_reduction, self.block_columns, element_size, self.num_stages, 1)
            if staged <= shared_memory_bytes:
                return self if block_rows == self.block_rows else replace(self, block_rows=block_rows)
        return None


@dataclass(frozen=True, slots=True)
class TriangleContractionRule:
    config: ContractionTile
    dtypes: tuple[torch.dtype, ...] | None = None
    segmented: bool | None = None
    min_tokens: int = 0
    max_tokens: int | None = None
    min_total_positions: int = 0

    def can_implement(self, problem: TriangleContractionProblem) -> bool:
        return (self.dtypes is None or problem.dtype in self.dtypes) and (
            self.segmented is None or problem.segmented == self.segmented
        )

    def is_preferred(self, problem: TriangleContractionProblem) -> bool:
        return (
            self.can_implement(problem)
            and (problem.segmented or problem.tokens >= self.min_tokens)
            and (problem.segmented or self.max_tokens is None or problem.tokens <= self.max_tokens)
            and problem.total_positions >= self.min_total_positions
        )


@dataclass(frozen=True, slots=True)
class TriangleNormProblem:
    num_groups: int
    num_positions: int
    pair_size: int
    hidden_size: int
    dtype: torch.dtype
    pair_width: int = 16
    hidden_width: int = 16


@dataclass(frozen=True, slots=True)
class LayerNormForwardTile:

    max_tile_values: int
    min_rows: int
    max_rows: int
    num_warps: int
    max_streamed_channels: int = 1024

    def __post_init__(self) -> None:
        validate_positive_parameters(
            max_tile_values=self.max_tile_values,
            min_rows=self.min_rows,
            max_rows=self.max_rows,
            num_warps=self.num_warps,
            max_streamed_channels=self.max_streamed_channels,
        )

    def block_rows(self, hidden_size: int) -> int:
        return max(self.min_rows, min(self.max_rows, self.max_tile_values // _full_width(hidden_size)))

    def block_hidden(self, hidden_size: int, block_rows: int) -> int:
        return min(_full_width(hidden_size), self.max_tile_values // block_rows)


@dataclass(frozen=True, slots=True)
class LayerNormBackwardTile:

    block_rows: int
    block_channels: int
    programs_per_multiprocessor: int
    num_warps: int
    num_stages: int
    block_hidden: int = 0
    projected_block_rows: int = 4
    projected_block_hidden: int = 512
    max_tile_values: int | None = None

    def __post_init__(self) -> None:
        validate_positive_parameters(
            programs_per_multiprocessor=self.programs_per_multiprocessor,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
            projected_block_rows=self.projected_block_rows,
            projected_block_hidden=self.projected_block_hidden,
        )
        if self.max_tile_values is not None:
            require_dot_block("max_tile_values", self.max_tile_values)
        require_dot_block("block_rows", self.block_rows)
        require_dot_block("block_channels", self.block_channels)

    def fit(self, hidden_width: int, element_size: int, shared_memory_bytes: int) -> LayerNormBackwardTile | None:
        for block_hidden in halved_dot_blocks(hidden_width):
            for block_channels in halved_dot_blocks(self.block_channels):
                for block_rows in halved_dot_blocks(self.block_rows):
                    staged = element_size * self.num_stages * block_channels * (block_rows + block_hidden)
                    # Leave registers for the operands and the row reductions alongside the FP32 accumulator.
                    accumulator_fits = block_rows * block_hidden <= self.num_warps * 32 * 128
                    if staged <= shared_memory_bytes and accumulator_fits:
                        return replace(
                            self, block_rows=block_rows, block_channels=block_channels, block_hidden=block_hidden
                        )
        return None


@dataclass(frozen=True, slots=True)
class TriangleNormRule(Generic[_ConfigT]):
    config: _ConfigT
    dtypes: tuple[torch.dtype, ...] | None = None
    pair_width: int | None = None
    hidden_width: int | None = None
    min_hidden_width: int = 0
    unaligned_position_bytes: int | None = None

    def can_implement(self, problem: TriangleNormProblem) -> bool:
        return (
            (self.dtypes is None or problem.dtype in self.dtypes)
            and (self.pair_width is None or problem.pair_width == self.pair_width)
            and (self.hidden_width is None or problem.hidden_width == self.hidden_width)
            and problem.hidden_width >= self.min_hidden_width
            and (
                self.unaligned_position_bytes is None
                or (problem.num_positions * problem.dtype.itemsize) % self.unaligned_position_bytes != 0
            )
        )

    def is_preferred(self, problem: TriangleNormProblem) -> bool:
        return self.can_implement(problem)


@dataclass(frozen=True, slots=True)
class ColumnSumTile:

    block_rows: int
    block_columns: int
    max_partitions: int
    num_warps: int

    def __post_init__(self) -> None:
        validate_positive_parameters(
            block_rows=self.block_rows,
            block_columns=self.block_columns,
            max_partitions=self.max_partitions,
            num_warps=self.num_warps,
        )


@dataclass(frozen=True, slots=True)
class PartialReductionTile:
    block_columns: int
    block_splits: int
    num_warps: int
    num_stages: int = 1

    def __post_init__(self) -> None:
        validate_positive_parameters(
            block_columns=self.block_columns,
            block_splits=self.block_splits,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
        )
        require_dot_block("block_columns", self.block_columns)
        require_dot_block("block_splits", self.block_splits)


@dataclass(frozen=True, slots=True)
class SparseWitnessTile:
    block_channels: int
    block_witnesses: int
    num_warps: int

    def __post_init__(self) -> None:
        validate_positive_parameters(
            block_channels=self.block_channels,
            block_witnesses=self.block_witnesses,
            num_warps=self.num_warps,
        )


@dataclass(frozen=True, slots=True)
class TrianglePhaseProfile(Generic[_ProblemT, _ConfigT]):
    generic: LaunchProfile[_ProblemT, _ConfigT]
    target_deltas: tuple[TargetProfile[LaunchProfileDelta[_ProblemT, _ConfigT]], ...] = ()

    def select(self, problem: _ProblemT, target: TargetDescriptor | None) -> _ConfigT:
        return select_launch_config(problem, self.generic, target=target, target_deltas=self.target_deltas)


@dataclass(frozen=True, slots=True)
class TriangleScheduleCatalog:

    projection_forward: TrianglePhaseProfile[TriangleGemmProblem, GemmTile]
    projection_backward: TrianglePhaseProfile[TriangleGemmProblem, GemmTile]
    output_forward: TrianglePhaseProfile[TriangleGemmProblem, GemmTile]
    output_backward: TrianglePhaseProfile[TriangleGemmProblem, GemmTile]
    grad_pair: TrianglePhaseProfile[TriangleGemmProblem, GemmTile]
    weight_backward: TrianglePhaseProfile[TriangleGemmProblem, GemmTile]
    contraction_forward: TrianglePhaseProfile[TriangleContractionProblem, ContractionTile]
    contraction_backward: TrianglePhaseProfile[TriangleContractionProblem, ContractionTile]
    layer_norm_forward: TrianglePhaseProfile[TriangleNormProblem, LayerNormForwardTile]
    layer_norm_backward: TrianglePhaseProfile[TriangleNormProblem, LayerNormBackwardTile]
    column_sum: TrianglePhaseProfile[TriangleGemmProblem, ColumnSumTile]
    partial_reduction: TrianglePhaseProfile[TriangleGemmProblem, PartialReductionTile]
    sparse_witness: TrianglePhaseProfile[TriangleGemmProblem, SparseWitnessTile]

    def resolve_gemm(
        self,
        phase: TriangleMultiplicationPhase,
        dtype: torch.dtype,
        num_rows: int,
        pair_size: int,
        hidden_size: int,
        shared_memory_bytes: int,
        *,
        out_channels: int | None = None,
        reduction_channels: int | None = None,
        operands: int = 2,
        target: TargetDescriptor | None = None,
    ) -> GemmTile | None:
        resolved_out = (
            (
                hidden_size
                if phase
                in (TriangleMultiplicationPhase.PROJECTION_FORWARD, TriangleMultiplicationPhase.PROJECTION_BACKWARD)
                else pair_size
            )
            if out_channels is None
            else out_channels
        )
        resolved_red = (
            (
                pair_size
                if phase
                in (TriangleMultiplicationPhase.PROJECTION_FORWARD, TriangleMultiplicationPhase.PROJECTION_BACKWARD)
                else hidden_size
            )
            if reduction_channels is None
            else reduction_channels
        )
        problem = TriangleGemmProblem(
            num_rows=max(1, num_rows),
            out_channels=max(1, resolved_out),
            reduction_channels=max(0, resolved_red),
            dtype=dtype,
            pair_size=pair_size,
            hidden_width=_full_width(hidden_size),
        )
        profile = self._gemm_profile(phase)
        tile = profile.select(problem, target)
        return tile.fit(dtype.itemsize, shared_memory_bytes, operands=operands)

    def resolve_contraction(
        self,
        phase: TriangleMultiplicationPhase,
        dtype: torch.dtype,
        num_matrices: int,
        tokens: int,
        total_positions: int,
        shared_memory_bytes: int,
        *,
        segmented: bool,
        target: TargetDescriptor | None = None,
    ) -> ContractionTile | None:
        problem = TriangleContractionProblem(
            num_matrices=max(1, num_matrices),
            tokens=max(1, tokens),
            total_positions=max(1, total_positions),
            dtype=dtype,
            segmented=segmented,
        )
        profile = (
            self.contraction_forward
            if phase is TriangleMultiplicationPhase.CONTRACTION_FORWARD
            else self.contraction_backward
        )
        tile = profile.select(problem, target)
        if not segmented:
            useful = max(MIN_DOT_BLOCK, next_power_of_two(max(1, tokens)))
            tile = replace(
                tile,
                block_rows=min(tile.block_rows, useful),
                block_columns=min(tile.block_columns, useful),
                block_reduction=min(tile.block_reduction, useful),
            )
        return tile.fit(dtype.itemsize, shared_memory_bytes)

    def resolve_layer_norm_forward(
        self,
        dtype: torch.dtype,
        num_groups: int,
        num_positions: int,
        pair_size: int,
        hidden_size: int,
        *,
        target: TargetDescriptor | None = None,
    ) -> LayerNormForwardTile:
        problem = TriangleNormProblem(
            num_groups=max(1, num_groups),
            num_positions=max(1, num_positions),
            pair_size=pair_size,
            hidden_size=hidden_size,
            dtype=dtype,
            pair_width=_full_width(pair_size),
            hidden_width=_full_width(hidden_size),
        )
        return self.layer_norm_forward.select(problem, target)

    def resolve_layer_norm_backward(
        self,
        dtype: torch.dtype,
        num_groups: int,
        num_positions: int,
        pair_size: int,
        hidden_size: int,
        shared_memory_bytes: int,
        *,
        target: TargetDescriptor | None = None,
    ) -> LayerNormBackwardTile | None:
        hidden_width = _full_width(hidden_size)
        problem = TriangleNormProblem(
            num_groups=max(1, num_groups),
            num_positions=max(1, num_positions),
            pair_size=pair_size,
            hidden_size=hidden_size,
            dtype=dtype,
            pair_width=_full_width(pair_size),
            hidden_width=hidden_width,
        )
        tile = self.layer_norm_backward.select(problem, target)
        return tile.fit(hidden_width, dtype.itemsize, shared_memory_bytes)

    def resolve_column_sum(
        self, dtype: torch.dtype, rows: int, width: int, target: TargetDescriptor | None
    ) -> ColumnSumTile:
        problem = TriangleGemmProblem(max(1, rows), max(1, width), 0, dtype)
        return self.column_sum.select(problem, target)

    def resolve_partial_reduction(
        self, dtype: torch.dtype, splits: int, width: int, target: TargetDescriptor | None
    ) -> PartialReductionTile:
        problem = TriangleGemmProblem(max(1, splits), max(1, width), 0, dtype)
        return self.partial_reduction.select(problem, target)

    def resolve_sparse_witness(
        self, dtype: torch.dtype, rows: int, channels: int, target: TargetDescriptor | None
    ) -> SparseWitnessTile:
        problem = TriangleGemmProblem(max(1, rows), max(1, channels), 0, dtype)
        return self.sparse_witness.select(problem, target)

    def _gemm_profile(self, phase: TriangleMultiplicationPhase) -> TrianglePhaseProfile[TriangleGemmProblem, GemmTile]:
        if phase is TriangleMultiplicationPhase.PROJECTION_FORWARD:
            return self.projection_forward
        if phase is TriangleMultiplicationPhase.PROJECTION_BACKWARD:
            return self.projection_backward
        if phase is TriangleMultiplicationPhase.OUTPUT_FORWARD:
            return self.output_forward
        if phase is TriangleMultiplicationPhase.OUTPUT_BACKWARD:
            return self.output_backward
        if phase is TriangleMultiplicationPhase.GRAD_PAIR:
            return self.grad_pair
        if phase is TriangleMultiplicationPhase.WEIGHT_BACKWARD:
            return self.weight_backward
        raise ValueError(f"unknown triangle multiplication GEMM phase: {phase}")


def _tile_bytes(rows: int, reduction: int, columns: int, element_size: int, stages: int, operands: int) -> int:
    if operands == 1:
        # A single dot can reuse its input staging space for the output layout conversion.
        inputs = stages * (rows + columns) * reduction * element_size
        return max(inputs, 4 * rows * columns)
    return dot_tile_shared_bytes(rows, reduction, columns, element_size, operands, buffers=stages)


def _full_width(channels: int) -> int:
    return max(16, next_power_of_two(max(1, channels)))
