# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from math import gcd, isqrt
from typing import Generic, TypeAlias, TypeVar

import torch
from torch import Tensor

from oops.core import (
    CoreTileConfig,
    LaunchProfile,
    LaunchProfileDelta,
    TargetDescriptor,
    TargetProfile,
    select_launch_candidates,
    select_launch_config,
    select_target_profile,
    target_delta_changes_config,
    validate_positive_parameters,
)
from oops.core.math import ceil_div, next_power_of_two
from oops.runtime import (
    CUDA_MAX_GRID_X,
    CUDA_MAX_GRID_YZ,
    FLOAT32_DOT_IEEE,
    MIN_DOT_REDUCTION,
    dot_tile_shared_bytes,
    halved_dot_blocks,
    narrowed_dot_tile,
    shared_memory_budget,
)
from oops.runtime.cuda import grid_3d_fits

SparseOuterProductMeanGradients: TypeAlias = tuple[
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
]


@dataclass(frozen=True, slots=True)
class DualProjectionProblem:
    rows: int
    channels: int
    hidden: int
    dtype: torch.dtype

    def __post_init__(self) -> None:
        validate_positive_parameters(rows=self.rows, hidden=self.hidden)
        if self.channels < 0:
            raise ValueError(f"channels must be non-negative; got {self.channels}")


@dataclass(frozen=True, slots=True)
class DualProjectionPlan:
    block_rows: int
    block_reduction: int
    block_hidden: int
    hidden_tiles: int
    num_warps: int
    num_stages: int
    flat_grid: bool

    @property
    def rows_per_launch(self) -> int:
        columns = self.hidden_tiles if self.flat_grid else 1
        return self.block_rows * (CUDA_MAX_GRID_X // columns)

    def grid(self, rows: int) -> tuple[int, ...]:
        row_tiles = ceil_div(rows, self.block_rows)
        return (row_tiles * self.hidden_tiles,) if self.flat_grid else (row_tiles, self.hidden_tiles)


def _make_dual_projection_plan(
    problem: DualProjectionProblem,
    config: CoreTileConfig,
    shared_memory_bytes: int,
    *,
    flat_grid: bool = False,
) -> DualProjectionPlan | None:
    configured_reduction = config.block_reduction
    if configured_reduction is None or not _core_config_is_legal(
        config,
        (config.block_rows, configured_reduction),
    ):
        return None
    block_hidden = config.block_channels or next_power_of_two(problem.hidden)
    block_reduction = max(MIN_DOT_REDUCTION, min(next_power_of_two(max(problem.channels, 1)), configured_reduction))
    # Reserve registers for the inputs and normalization alongside the two FP32 accumulators.
    accumulator_elements = config.num_warps * 32 * 64
    tile = narrowed_dot_tile(
        (
            (rows, columns)
            for columns in halved_dot_blocks(block_hidden, floor=min(16, block_hidden))
            for rows in halved_dot_blocks(config.block_rows)
            if 2 * rows * columns <= accumulator_elements
        ),
        block_reduction,
        problem.dtype.itemsize,
        shared_memory_bytes,
        buffers=config.num_stages,
    )
    if tile is None:
        return None
    block_rows, block_hidden = tile
    hidden_tiles = ceil_div(problem.hidden, block_hidden)
    if hidden_tiles > CUDA_MAX_GRID_X:
        return None
    return DualProjectionPlan(
        block_rows=block_rows,
        block_reduction=block_reduction,
        block_hidden=block_hidden,
        hidden_tiles=hidden_tiles,
        num_warps=config.num_warps,
        num_stages=config.num_stages,
        flat_grid=flat_grid or hidden_tiles > CUDA_MAX_GRID_YZ,
    )


@dataclass(frozen=True, slots=True)
class PairTailProblem:
    pair_rows: int
    tokens: int
    channels: int
    hidden: int
    dtype: torch.dtype

    def __post_init__(self) -> None:
        validate_positive_parameters(
            pair_rows=self.pair_rows,
            tokens=self.tokens,
            channels=self.channels,
            hidden=self.hidden,
        )

    @property
    def total_pairs(self) -> int:
        return self.pair_rows * self.tokens


@dataclass(frozen=True, slots=True)
class PairTailPlan:
    grid: tuple[int, int, int]
    row_aligned: bool
    flat_grid: bool
    block_rows: int
    block_channels: int
    block_hidden: int
    num_warps: int
    num_stages: int

    def grid_fits(self) -> bool:
        return grid_3d_fits(self.grid)


@dataclass(frozen=True, slots=True)
class PairWeightBackwardPlan:
    grid: tuple[int, int]
    parts: int
    block_channels: int = 32
    block_hidden: int = 64
    block_pairs: int = 64
    num_stages: int = 3


def _make_pair_weight_backward_plan(
    problem: PairTailProblem,
    projection_dtype: torch.dtype,
    input_precision: str,
    shared_memory_bytes: int,
    weight_tile: int,
) -> PairWeightBackwardPlan | None:
    cells = problem.channels * problem.hidden
    widened_ieee = (
        projection_dtype is torch.float32 and problem.dtype is not torch.float32 and input_precision == FLOAT32_DOT_IEEE
    )
    block_pairs = 32 if widened_ieee else 64
    num_stages = 2 if widened_ieee else 3
    block_channels = weight_tile if problem.channels >= 128 and shared_memory_bytes >= 64 * 1024 else 32
    block_hidden = min(weight_tile, max(64, next_power_of_two(problem.hidden)))
    if widened_ieee:
        block_channels = 32
    for stages in range(num_stages, 0, -1):
        tile = narrowed_dot_tile(
            ((rows, block_hidden) for rows in halved_dot_blocks(block_channels)),
            block_pairs,
            max(projection_dtype.itemsize, problem.dtype.itemsize),
            shared_memory_bytes,
            operands=1,
            buffers=stages,
        )
        if tile is not None:
            break
    else:
        return None
    block_channels = tile[0]
    tiles = ceil_div(problem.channels, block_channels) * ceil_div(problem.hidden, block_hidden)
    desired_parts = max(32 if widened_ieee else 16, ceil_div(512, tiles))
    outer_bytes = problem.total_pairs * problem.hidden * problem.dtype.itemsize
    parts = min(
        64,
        desired_parts,
        max(1, ceil_div(problem.total_pairs, 256)),
        max(1, min(16 << 20, outer_bytes) // (4 * cells)),
    )
    grid = (tiles, parts)
    return PairWeightBackwardPlan(
        grid,
        parts,
        block_channels=block_channels,
        block_hidden=block_hidden,
        block_pairs=block_pairs,
        num_stages=stages,
    )


def _make_pair_tail_plan(
    problem: PairTailProblem,
    config: CoreTileConfig,
    shared_memory_bytes: int,
) -> PairTailPlan | None:
    block_channels = config.block_channels
    block_hidden = config.block_reduction
    if (
        block_channels is None
        or block_hidden is None
        or not _core_config_is_legal(
            config,
            (config.block_rows, block_channels, block_hidden),
        )
    ):
        return None
    tile = narrowed_dot_tile(
        ((rows, block_channels) for rows in halved_dot_blocks(config.block_rows)),
        block_hidden,
        problem.dtype.itemsize,
        shared_memory_bytes,
        operands=1,
        buffers=config.num_stages,
    )
    if tile is None:
        return None
    block_rows = tile[0]
    grid, row_aligned, flat_grid = _pair_projection_grid(
        problem.pair_rows, problem.tokens, block_rows, ceil_div(problem.channels, block_channels)
    )
    plan = PairTailPlan(
        grid=grid,
        row_aligned=row_aligned,
        flat_grid=flat_grid,
        block_rows=block_rows,
        block_channels=block_channels,
        block_hidden=block_hidden,
        num_warps=config.num_warps,
        num_stages=config.num_stages,
    )
    return plan if plan.grid_fits() else None


@dataclass(frozen=True, slots=True)
class PairBackwardProblem:
    pair_rows: int
    tokens: int
    hidden: int
    dtype: torch.dtype

    def __post_init__(self) -> None:
        validate_positive_parameters(
            pair_rows=self.pair_rows,
            tokens=self.tokens,
            hidden=self.hidden,
        )

    @property
    def total_pairs(self) -> int:
        return self.pair_rows * self.tokens


@dataclass(frozen=True, slots=True)
class PairBackwardPlan:
    grid: tuple[int, int, int]
    row_aligned: bool
    flat_grid: bool
    block_rows: int
    block_hidden: int
    block_channels: int
    num_warps: int
    num_stages: int

    def grid_fits(self) -> bool:
        return grid_3d_fits(self.grid)


def _make_pair_backward_plan(
    problem: PairBackwardProblem,
    config: CoreTileConfig,
    shared_memory_bytes: int,
) -> PairBackwardPlan | None:
    block_hidden = config.block_channels
    if block_hidden is not None:
        block_hidden = min(block_hidden, max(16, next_power_of_two(problem.hidden)))
    block_channels = config.block_reduction
    if (
        block_hidden is None
        or block_channels is None
        or not _core_config_is_legal(
            config,
            (config.block_rows, block_hidden, block_channels),
        )
    ):
        return None
    tile = narrowed_dot_tile(
        ((rows, block_hidden) for rows in halved_dot_blocks(config.block_rows)),
        block_channels,
        problem.dtype.itemsize,
        shared_memory_bytes,
        operands=1,
        buffers=config.num_stages,
    )
    if tile is None:
        return None
    block_rows = tile[0]
    if not torch.compiler.is_compiling() and not isinstance(problem.total_pairs, torch.SymInt):
        block_rows = min(block_rows, max(16, next_power_of_two(problem.total_pairs)))
    grid, row_aligned, flat_grid = _pair_projection_grid(
        problem.pair_rows, problem.tokens, block_rows, ceil_div(problem.hidden, block_hidden)
    )
    plan = PairBackwardPlan(
        grid=grid,
        row_aligned=row_aligned,
        flat_grid=flat_grid,
        block_rows=block_rows,
        block_hidden=block_hidden,
        block_channels=block_channels,
        num_warps=config.num_warps,
        num_stages=config.num_stages,
    )
    return plan if plan.grid_fits() else None


_ProblemT = TypeVar("_ProblemT")


_ConfigT = TypeVar("_ConfigT")


CHUNK_SAMPLE = 0


CHUNK_MSA_START = 1
CHUNK_DEPTH = 2

CHUNK_TOKENS = 3
CHUNK_QUERY_START = 4
CHUNK_QUERY_COUNT = 5
CHUNK_PAIR_START = 6
CHUNK_PAIR_COUNT = 7
CHUNK_DESCRIPTOR_WIDTH = 8


class SegmentedOuterProductMeanPhase(Enum):
    OUTER = "outer"
    COUNT = "count"
    MASK_BACKWARD = "mask_backward"


@dataclass(frozen=True, slots=True)
class SegmentedOuterProductMeanBackwardNeeds:

    left: bool = False
    right: bool = False
    mask: bool = False
    weight: bool = False
    bias: bool = False
    divide_before_projection: bool = True

    @property
    def bias_requires_count(self) -> bool:
        return self.bias and not self.divide_before_projection

    @property
    def activation(self) -> bool:
        return self.left or self.right

    @property
    def parameter_or_count(self) -> bool:
        return self.mask or self.weight or self.bias_requires_count

    @property
    def bounded(self) -> bool:
        return self.activation or self.parameter_or_count


@dataclass(frozen=True, slots=True)
class SegmentedOuterProductMeanProblem:

    num_samples: int
    total_msa_rows: int
    total_pair_cells: int
    hidden_channels: int
    output_channels: int
    dtype: torch.dtype
    projection_dtype: torch.dtype
    input_precision: str

    def __post_init__(self) -> None:
        validate_positive_parameters(
            num_samples=self.num_samples,
            total_msa_rows=self.total_msa_rows,
            total_pair_cells=self.total_pair_cells,
            output_channels=self.output_channels,
        )

    @property
    def outer_pair_bytes(self) -> int:
        return self.hidden_channels * self.hidden_channels * self.dtype.itemsize

    @property
    def projected_pair_bytes(self) -> int:
        return self.output_channels * self.projection_dtype.itemsize

    @property
    def cast_outer_pair_bytes(self) -> int:
        if self.dtype == self.projection_dtype:
            return 0
        return self.hidden_channels * self.hidden_channels * self.projection_dtype.itemsize

    @property
    def forward_pair_workspace_bytes(self) -> int:
        # The fused projection writes directly into the final output.
        return self.outer_pair_bytes + self.cast_outer_pair_bytes + 8 + CHUNK_DESCRIPTOR_WIDTH * 8

    def backward_pair_chunk(
        self, needs: SegmentedOuterProductMeanBackwardNeeds, workspace: int, *, weight_workspace: int = 0
    ) -> int:
        available = workspace - self.backward_static_workspace_bytes(needs)
        # Reserve room for projected values and both FP32 temporaries by default.
        staged = self.projected_pair_bytes + 2 * self.output_channels * torch.float32.itemsize
        # The split weight reduction runs after the FP32 quotient is released.
        # It retains only the projected gradient when division follows projection.
        projected = 0 if needs.divide_before_projection else self.projected_pair_bytes
        weight_live = self._backward_pair_workspace_bytes(needs, projected)
        pairs = max(
            1,
            min(
                available // self._backward_pair_workspace_bytes(needs, staged),
                (available - weight_workspace) // weight_live,
            ),
        )
        if not needs.right or self.dtype is torch.float32:
            return pairs

        # The final right-gradient cast runs after the last panel is released.
        # Within its footprint, charge only live buffers. Pre-projection division
        # reads a view, while post-projection division keeps a quotient and cast.
        cast_bytes = self.total_msa_rows * self.hidden_channels * self.dtype.itemsize
        projected_bytes = 0
        if not needs.divide_before_projection:
            projected_bytes = self.output_channels * (torch.float32.itemsize + self.projection_dtype.itemsize)
        live = self._backward_pair_workspace_bytes(needs, projected_bytes)
        # The bias reduction finishes before either pair tile is allocated.
        # Bound the non-projection buffers separately from the full live peak.
        panel_limit = (available - weight_workspace) // self._backward_pair_workspace_bytes(needs, 0)
        weight_limit = (cast_bytes - weight_workspace) // weight_live
        return max(pairs, min(panel_limit, cast_bytes // live, weight_limit))

    def _backward_pair_workspace_bytes(
        self, needs: SegmentedOuterProductMeanBackwardNeeds, projected_bytes: int
    ) -> int:
        peaks: list[int] = []
        if needs.activation:
            peaks.append(8 + self.outer_pair_bytes + projected_bytes)
        if needs.weight:
            peaks.append(8 + self.outer_pair_bytes + self.cast_outer_pair_bytes + projected_bytes)
        if needs.mask:
            peaks.append(
                8
                + torch.float32.itemsize
                + self.outer_pair_bytes
                + self.cast_outer_pair_bytes
                + self.output_channels * (16 + 2 * self.projection_dtype.itemsize)
            )
        if needs.bias_requires_count and projected_bytes:
            peaks.append(8 + self.output_channels * 8)
        return max(peaks, default=0) + CHUNK_DESCRIPTOR_WIDTH * 8

    def backward_static_workspace_bytes(self, needs: SegmentedOuterProductMeanBackwardNeeds) -> int:
        weight = (
            self.hidden_channels * self.hidden_channels * self.output_channels * (4 + self.projection_dtype.itemsize)
            if needs.weight
            else 0
        )
        bias = self.output_channels * 8 if needs.bias else 0
        return weight + bias


@dataclass(frozen=True, slots=True)
class SegmentedOuterProductMeanConfig:
    block_rows: int
    block_columns: int
    block_reduction: int
    programs_per_multiprocessor: int
    workspace_bytes: int
    num_warps: int
    num_stages: int
    min_tiles_per_program: int = 0

    def __post_init__(self) -> None:
        validate_positive_parameters(
            block_rows=self.block_rows,
            block_columns=self.block_columns,
            block_reduction=self.block_reduction,
            programs_per_multiprocessor=self.programs_per_multiprocessor,
            workspace_bytes=self.workspace_bytes,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
        )
        for name, value in (
            ("block_rows", self.block_rows),
            ("block_columns", self.block_columns),
            ("block_reduction", self.block_reduction),
        ):
            if value & (value - 1):
                raise ValueError(f"{name} must be a power of two; got {value}")
        for name, value in (
            ("block_rows", self.block_rows),
            ("block_columns", self.block_columns),
            ("block_reduction", self.block_reduction),
        ):
            if value < 16:
                raise ValueError(f"{name} must be at least 16 for tl.dot; got {value}")
        if self.min_tiles_per_program < 0:
            raise ValueError("min_tiles_per_program must be non-negative")


@dataclass(frozen=True, slots=True)
class SegmentedOuterProductMeanRule:
    config: SegmentedOuterProductMeanConfig
    dtypes: tuple[torch.dtype, ...]
    min_hidden_channels: int | None = None
    max_hidden_channels: int | None = None
    min_pair_cells: int = 0
    input_precisions: tuple[str, ...] | None = None
    max_samples: int | None = None
    projection_dtypes: tuple[torch.dtype, ...] | None = None

    def __post_init__(self) -> None:
        validate_positive_parameters(
            min_hidden_channels=self.min_hidden_channels,
            max_hidden_channels=self.max_hidden_channels,
        )
        if (
            self.min_hidden_channels is not None
            and self.max_hidden_channels is not None
            and self.min_hidden_channels > self.max_hidden_channels
        ):
            raise ValueError("min_hidden_channels must not exceed max_hidden_channels")

    def can_implement(self, problem: SegmentedOuterProductMeanProblem) -> bool:
        return (
            problem.dtype in self.dtypes
            and (self.projection_dtypes is None or problem.projection_dtype in self.projection_dtypes)
            and (self.input_precisions is None or problem.input_precision in self.input_precisions)
            and (self.min_hidden_channels is None or problem.hidden_channels >= self.min_hidden_channels)
            and (self.max_hidden_channels is None or problem.hidden_channels <= self.max_hidden_channels)
        )

    def is_preferred(self, problem: SegmentedOuterProductMeanProblem) -> bool:
        return (
            self.can_implement(problem)
            and (self.max_samples is None or problem.num_samples <= self.max_samples)
            and problem.total_pair_cells >= self.min_pair_cells
        )


@dataclass(frozen=True, slots=True)
class SegmentedOuterProductMeanPhaseProfile(Generic[_ProblemT, _ConfigT]):
    generic: LaunchProfile[_ProblemT, _ConfigT]
    target_deltas: tuple[TargetProfile[LaunchProfileDelta[_ProblemT, _ConfigT]], ...] = ()


@dataclass(frozen=True, slots=True)
class SegmentedOuterProductMeanPlan:
    phase: SegmentedOuterProductMeanPhase
    grid: tuple[int]
    config: SegmentedOuterProductMeanConfig
    pair_chunk: int
    input_precision: str

    def grid_fits(self) -> bool:
        return 0 < self.grid[0] <= CUDA_MAX_GRID_X


@dataclass(frozen=True, slots=True, eq=False)
class SegmentedOuterProductMeanScheduleCatalog:
    outer: SegmentedOuterProductMeanPhaseProfile[SegmentedOuterProductMeanProblem, SegmentedOuterProductMeanConfig]
    count: SegmentedOuterProductMeanPhaseProfile[SegmentedOuterProductMeanProblem, SegmentedOuterProductMeanConfig]
    mask_backward: SegmentedOuterProductMeanPhaseProfile[
        SegmentedOuterProductMeanProblem, SegmentedOuterProductMeanConfig
    ]
    workspace_targets: tuple[TargetProfile[tuple[int, int]], ...]

    def workspace_bytes(
        self, config: SegmentedOuterProductMeanConfig, target: TargetDescriptor | None
    ) -> tuple[int, int]:
        default = (config.workspace_bytes, config.workspace_bytes)
        return select_target_profile(default, target=target, profiles=self.workspace_targets)

    def resolve(
        self,
        problem: SegmentedOuterProductMeanProblem,
        phase: SegmentedOuterProductMeanPhase,
        *,
        target: TargetDescriptor | None,
        portable: bool = False,
    ) -> SegmentedOuterProductMeanPlan:
        profile = self._profile(phase)
        config = _select_segmented_config(profile, problem, None if portable else target)
        if portable:
            programs = 1
        else:
            if target is None or target.resources.multiprocessor_count is None:
                raise ValueError("segmented outer_product_mean requires a target multiprocessor count")
            programs = target.resources.multiprocessor_count * config.programs_per_multiprocessor
        workspace, _ = self.workspace_bytes(config, target)
        pair_chunk = max(1, workspace // problem.forward_pair_workspace_bytes)
        config, pair_chunk = _fit_segmented_row_reuse(problem, phase, profile, config, programs, target, pair_chunk)
        plan = SegmentedOuterProductMeanPlan(phase, (programs,), config, pair_chunk, problem.input_precision)
        if not plan.grid_fits():
            raise ValueError(f"segmented outer_product_mean has no launchable {phase.value} plan")
        return plan

    def resolve_backward(
        self,
        problem: SegmentedOuterProductMeanProblem,
        phase: SegmentedOuterProductMeanPhase,
        needs: SegmentedOuterProductMeanBackwardNeeds,
        *,
        target: TargetDescriptor | None,
        portable: bool = False,
    ) -> SegmentedOuterProductMeanPlan:
        if not needs.bounded:
            raise ValueError("segmented outer_product_mean requested a bounded plan for an unbounded-free VJP")
        profile = self._profile(phase)
        config = _select_segmented_config(profile, problem, None if portable else target)
        if portable:
            programs = 1
        else:
            if target is None or target.resources.multiprocessor_count is None:
                raise ValueError("segmented outer_product_mean requires a target multiprocessor count")
            programs = target.resources.multiprocessor_count * config.programs_per_multiprocessor
        _, workspace = self.workspace_bytes(config, target)
        pair_chunk = problem.backward_pair_chunk(needs, workspace)
        config, pair_chunk = _fit_segmented_row_reuse(problem, phase, profile, config, programs, target, pair_chunk)
        plan = SegmentedOuterProductMeanPlan(phase, (programs,), config, pair_chunk, problem.input_precision)
        if not plan.grid_fits():
            raise ValueError(f"segmented outer_product_mean has no launchable {phase.value} backward plan")
        return plan

    def supports(self, problem: SegmentedOuterProductMeanProblem, phase: SegmentedOuterProductMeanPhase) -> bool:
        profile = self._profile(phase)
        for config in select_launch_candidates(
            problem,
            profile.generic,
            target_deltas=profile.target_deltas,
        ):
            try:
                plan = _portable_plan(problem, phase, config)
            except ValueError:
                return False
            if not plan.grid_fits():
                return False
        return True

    def supports_backward(
        self,
        problem: SegmentedOuterProductMeanProblem,
        phase: SegmentedOuterProductMeanPhase,
        needs: SegmentedOuterProductMeanBackwardNeeds,
    ) -> bool:
        if not needs.bounded:
            return True
        profile = self._profile(phase)
        for config in select_launch_candidates(
            problem,
            profile.generic,
            target_deltas=profile.target_deltas,
        ):
            try:
                plan = _portable_backward_plan(problem, phase, config, needs)
            except ValueError:
                return False
            if not plan.grid_fits():
                return False
        return True

    def target_changes_plan(self, problem: SegmentedOuterProductMeanProblem) -> bool:
        return any(
            target_delta_changes_config(problem, profile.generic, profile.target_deltas)
            for profile in (self.outer, self.count, self.mask_backward)
        )

    def _profile(
        self,
        phase: SegmentedOuterProductMeanPhase,
    ) -> SegmentedOuterProductMeanPhaseProfile[SegmentedOuterProductMeanProblem, SegmentedOuterProductMeanConfig]:
        if phase is SegmentedOuterProductMeanPhase.OUTER:
            return self.outer
        if phase is SegmentedOuterProductMeanPhase.COUNT:
            return self.count
        if phase is SegmentedOuterProductMeanPhase.MASK_BACKWARD:
            return self.mask_backward
        raise ValueError(f"unknown segmented outer_product_mean phase: {phase}")


def _make_segmented_outer_product_mean_chunk_schedule(
    msa_sizes: torch.Tensor,
    pair_offsets: torch.Tensor,
    pair_budget: int,
    query_tile: int,
) -> torch.Tensor:
    if (
        msa_sizes.device.type != "cpu"
        or msa_sizes.dtype is not torch.int64
        or msa_sizes.dim() != 2
        or msa_sizes.shape[1] < 2
    ):
        raise ValueError("segmented outer_product_mean msa_sizes must be a two-dimensional CPU int64 tensor")
    if (
        pair_offsets.device.type != "cpu"
        or pair_offsets.dtype is not torch.int64
        or pair_offsets.dim() != 1
        or pair_offsets.shape[0] != msa_sizes.shape[0] + 1
    ):
        raise ValueError("segmented outer_product_mean pair_offsets must contain one CPU int64 boundary per sample")
    if pair_budget <= 0:
        raise ValueError("segmented outer_product_mean pair budget must be positive")

    depths = msa_sizes[:, 0]
    tokens = msa_sizes[:, 1]
    if bool(torch.any(depths < 0)) or bool(torch.any(tokens < 0)):
        raise ValueError("segmented outer_product_mean chunk schedule requires nonnegative M and N")
    if pair_budget < int(tokens.max().item()):
        raise ValueError("segmented outer_product_mean workspace cannot hold one complete pair row")
    rows_per_chunk = torch.minimum(tokens, torch.div(pair_budget, tokens.clamp_min(1), rounding_mode="floor"))
    if query_tile > 1:
        # Avoid computing a masked tail on every wave of a split sample.
        aligned = rows_per_chunk // query_tile * query_tile
        rows_per_chunk = torch.where((aligned > 0) & (rows_per_chunk < tokens), aligned, rows_per_chunk)
    chunks_per_sample = torch.div(
        tokens + rows_per_chunk.clamp_min(1) - 1, rows_per_chunk.clamp_min(1), rounding_mode="floor"
    )
    total_chunks = int(chunks_per_sample.sum().item())
    samples = torch.repeat_interleave(
        torch.arange(msa_sizes.shape[0], device=msa_sizes.device, dtype=torch.int64),
        chunks_per_sample,
        output_size=total_chunks,
    )
    chunk_boundaries = torch.nn.functional.pad(chunks_per_sample.cumsum(0), (1, 0))
    sample_chunk_starts = torch.repeat_interleave(
        chunk_boundaries[:-1],
        chunks_per_sample,
        output_size=total_chunks,
    )
    local_chunks = torch.arange(total_chunks, device=msa_sizes.device, dtype=torch.int64) - sample_chunk_starts
    chunk_rows = rows_per_chunk.index_select(0, samples)
    sample_tokens = tokens.index_select(0, samples)
    query_starts = local_chunks * chunk_rows
    query_counts = torch.minimum(chunk_rows, sample_tokens - query_starts)
    packed_sizes = depths * tokens
    msa_starts = torch.nn.functional.pad(packed_sizes.cumsum(0), (1, 0))[:-1].index_select(0, samples)
    pair_starts = pair_offsets[:-1].index_select(0, samples) + query_starts * sample_tokens
    pair_counts = query_counts * sample_tokens
    return torch.stack(
        (
            samples,
            msa_starts,
            depths.index_select(0, samples),
            sample_tokens,
            query_starts,
            query_counts,
            pair_starts,
            pair_counts,
        ),
        dim=1,
    ).contiguous()


def _make_segmented_outer_product_mean_wave_schedule(
    chunks: torch.Tensor,
    pair_budget: int,
) -> torch.Tensor:
    if (
        chunks.device.type != "cpu"
        or chunks.dtype is not torch.int64
        or chunks.dim() != 2
        or chunks.shape[1] != CHUNK_DESCRIPTOR_WIDTH
        or chunks.shape[0] == 0
    ):
        raise ValueError("segmented outer_product_mean chunks must be a non-empty CPU int64 descriptor table")
    if pair_budget <= 0:
        raise ValueError("segmented outer_product_mean pair budget must be positive")
    max_pair_count = int(chunks[:, CHUNK_PAIR_COUNT].max().item())
    descriptors_per_wave = pair_budget // max_pair_count
    if descriptors_per_wave < 1:
        raise ValueError("segmented outer_product_mean workspace cannot hold one chunk descriptor")
    return (
        torch.arange(
            0,
            chunks.shape[0] + descriptors_per_wave,
            descriptors_per_wave,
            device=chunks.device,
            dtype=torch.int64,
        )
        .clamp_max(chunks.shape[0])
        .unique_consecutive()
    )


@dataclass(frozen=True, slots=True)
class SegmentedOuterProductMeanWave:
    descriptor_start: int
    descriptor_end: int
    pair_start: int
    pair_count: int
    host_rows: tuple[tuple[int, ...], ...]


def _descriptor_batches(
    msa_sizes_cpu: Tensor, pair_offsets_cpu: Tensor, pair_budget: int, query_tile: int
) -> tuple[tuple[Tensor, tuple[SegmentedOuterProductMeanWave, ...]], ...]:
    sizes = tuple((row[0], row[1]) for row in msa_sizes_cpu.tolist())
    pair_offsets = tuple(pair_offsets_cpu.tolist())
    # Retain only small, immutable host descriptors. Transfers use fresh pinned storage per call.
    if len(sizes) + sum(tokens for _, tokens in sizes) <= 4096:
        return _cached_descriptor_batches(sizes, pair_offsets, pair_budget, query_tile)
    return _segmented_outer_product_mean_descriptor_batches(sizes, pair_offsets, pair_budget, query_tile)


def _pair_projection_grid(
    pair_rows: int,
    tokens: int,
    block_rows: int,
    feature_tiles: int,
) -> tuple[tuple[int, int, int], bool, bool]:
    # Visit all feature tiles for one query together so they can reuse the same pair rows.
    row_grid = (ceil_div(tokens, block_rows), feature_tiles, pair_rows)
    pair_tiles = ceil_div(pair_rows * tokens, block_rows)
    if grid_3d_fits(row_grid) and row_grid[0] * pair_rows * 8 <= pair_tiles * 9:
        return row_grid, True, False
    grid = (pair_tiles, feature_tiles, 1)
    if grid_3d_fits(grid):
        return grid, False, False
    programs = pair_tiles * feature_tiles
    launch_rows = min(programs, CUDA_MAX_GRID_X)
    return (launch_rows, ceil_div(programs, launch_rows), 1), False, True


def _core_config_is_legal(config: CoreTileConfig, required_blocks: tuple[int, ...]) -> bool:
    return all(_is_power_of_two(value) for value in required_blocks) and config.num_warps in (1, 2, 4, 8)


def _is_power_of_two(value: int) -> bool:
    return value > 0 and value & (value - 1) == 0


def _resident_left_tile(
    tiles: tuple[CoreTileConfig, ...], target: TargetDescriptor, depth: int, columns: int, dtype: torch.dtype
) -> CoreTileConfig | None:
    # Prefer the first tile that can keep the whole narrow grid resident.
    # Larger grids benefit from the regular GEMM tiles and their operand reuse.
    for tile in tiles:
        assert tile.block_channels is not None and tile.block_reduction is not None
        shared = dot_tile_shared_bytes(
            tile.block_rows,
            tile.block_reduction,
            tile.block_channels,
            dtype.itemsize,
            operands=1,
            buffers=tile.num_stages,
        )
        per_sm = (target.resources.shared_memory_per_multiprocessor or 0) // shared
        programs = ceil_div(depth, tile.block_rows) * ceil_div(columns, tile.block_channels)
        if programs <= per_sm * (target.resources.multiprocessor_count or 0):
            return tile
    return None


def _select_segmented_config(
    profile: SegmentedOuterProductMeanPhaseProfile[SegmentedOuterProductMeanProblem, SegmentedOuterProductMeanConfig],
    problem: SegmentedOuterProductMeanProblem,
    target: TargetDescriptor | None,
) -> SegmentedOuterProductMeanConfig:
    config = select_launch_config(problem, profile.generic, target=target, target_deltas=profile.target_deltas)
    if config.min_tiles_per_program and target is not None:
        multiprocessors = target.resources.multiprocessor_count
        if multiprocessors is None:
            return profile.generic.default
        programs = multiprocessors * config.programs_per_multiprocessor
        tile_elements = config.block_rows * config.block_columns
        work_elements = problem.total_pair_cells * problem.hidden_channels**2
        if work_elements < config.min_tiles_per_program * programs * tile_elements:
            return profile.generic.default
    return config


def _fit_segmented_row_reuse(
    problem: SegmentedOuterProductMeanProblem,
    phase: SegmentedOuterProductMeanPhase,
    profile: SegmentedOuterProductMeanPhaseProfile,
    config: SegmentedOuterProductMeanConfig,
    programs: int,
    target: TargetDescriptor | None,
    pair_chunk: int,
) -> tuple[SegmentedOuterProductMeanConfig, int]:
    fallback = profile.generic.default
    if config.block_rows <= fallback.block_rows or not any(rule.config is config for rule in profile.generic.rules):
        return config, pair_chunk
    if (
        problem.num_samples != 1
        or problem.hidden_channels % config.block_columns
        or target is None
        or "tf32_tensor_core" not in target.features
    ):
        return fallback, pair_chunk
    tokens = isqrt(problem.total_pair_cells)
    flattened = tokens * problem.hidden_channels
    matrices: tuple[tuple[int, int], ...]
    if phase is SegmentedOuterProductMeanPhase.OUTER:
        matrices = ((flattened, flattened),)
        query_unit = config.block_rows // gcd(config.block_rows, problem.hidden_channels)
    elif phase is SegmentedOuterProductMeanPhase.COUNT:
        matrices = ((tokens, tokens),)
        query_unit = config.block_rows
    else:
        return fallback, pair_chunk
    effective_chunk = pair_chunk
    if problem.total_pair_cells > pair_chunk:
        unit_cells = tokens * query_unit
        effective_chunk = pair_chunk // unit_cells * unit_cells
        if effective_chunk == 0 or tokens % query_unit:
            return fallback, pair_chunk
        if phase is SegmentedOuterProductMeanPhase.OUTER:
            matrices = ((query_unit * problem.hidden_channels, flattened),)
        elif phase is SegmentedOuterProductMeanPhase.COUNT:
            matrices = ((query_unit, tokens),)
    for rows, columns in matrices:
        if (
            ceil_div(rows, config.block_rows) * config.block_rows
            > ceil_div(rows, fallback.block_rows) * fallback.block_rows
        ):
            return fallback, pair_chunk
        if ceil_div(rows, config.block_rows) * ceil_div(columns, config.block_columns) < programs:
            return fallback, pair_chunk
    budget = 47 * 1024 if target is None else shared_memory_budget(target)
    staged = dot_tile_shared_bytes(
        config.block_rows, config.block_reduction, config.block_columns, 4, 1, buffers=config.num_stages
    )
    return (config, effective_chunk) if staged <= budget else (fallback, pair_chunk)


def _portable_plan(
    problem: SegmentedOuterProductMeanProblem,
    phase: SegmentedOuterProductMeanPhase,
    config: SegmentedOuterProductMeanConfig,
) -> SegmentedOuterProductMeanPlan:
    pair_chunk = max(1, config.workspace_bytes // problem.forward_pair_workspace_bytes)
    return SegmentedOuterProductMeanPlan(phase, (1,), config, pair_chunk, problem.input_precision)


def _portable_backward_plan(
    problem: SegmentedOuterProductMeanProblem,
    phase: SegmentedOuterProductMeanPhase,
    config: SegmentedOuterProductMeanConfig,
    needs: SegmentedOuterProductMeanBackwardNeeds,
) -> SegmentedOuterProductMeanPlan:
    pair_chunk = problem.backward_pair_chunk(needs, config.workspace_bytes)
    return SegmentedOuterProductMeanPlan(phase, (1,), config, pair_chunk, problem.input_precision)


def _segmented_outer_product_mean_descriptor_batches(
    sizes: tuple[tuple[int, int], ...],
    pair_offsets: tuple[int, ...],
    pair_budget: int,
    query_tile: int,
) -> tuple[tuple[Tensor, tuple[SegmentedOuterProductMeanWave, ...]], ...]:
    # A query row and all of its keys are the smallest physical GEMM panel.
    pair_budget = max(pair_budget, max(tokens for _, tokens in sizes))
    descriptors = _make_segmented_outer_product_mean_chunk_schedule(
        torch.tensor(sizes, device="cpu", dtype=torch.int64),
        torch.tensor(pair_offsets, device="cpu", dtype=torch.int64),
        pair_budget,
        query_tile,
    )
    boundaries = _make_segmented_outer_product_mean_wave_schedule(descriptors, pair_budget).tolist()
    rows = tuple(map(tuple, descriptors.tolist()))
    descriptor_limit = (1 << 20) // (CHUNK_DESCRIPTOR_WIDTH * descriptors.element_size())
    batches = []
    row = 0
    while row < len(boundaries) - 1:
        first = boundaries[row]
        limit = max(boundaries[row + 1], first + descriptor_limit)
        waves = []
        while row < len(boundaries) - 1 and boundaries[row + 1] <= limit:
            start, end = boundaries[row : row + 2]
            wave_rows = rows[start:end]
            pair_start = wave_rows[0][CHUNK_PAIR_START]
            pair_count = sum(record[CHUNK_PAIR_COUNT] for record in wave_rows)
            if wave_rows[-1][CHUNK_PAIR_START] + wave_rows[-1][CHUNK_PAIR_COUNT] != pair_start + pair_count:
                raise RuntimeError("segmented outer_product_mean query descriptors lost global pair contiguity")
            waves.append(SegmentedOuterProductMeanWave(start - first, end - first, pair_start, pair_count, wave_rows))
            row += 1
        batches.append((descriptors[first : boundaries[row]], tuple(waves)))
    return tuple(batches)


_cached_descriptor_batches = lru_cache(maxsize=32)(_segmented_outer_product_mean_descriptor_batches)
