# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch

from oops.core import validate_positive_parameters
from oops.core.math import ceil_div, next_power_of_two, require_power_of_two
from oops.runtime import INT32_MAX, require_shape
from oops.runtime.cuda import MAX_FEATURE_TILES, feature_grid
from oops.runtime.tiles import require_num_warps


@dataclass(frozen=True, slots=True)
class SmoothLddtDenseProblem:
    batch: int
    atoms: int
    dtype: torch.dtype | None = None
    multiprocessor_count: int = 1
    max_threads_per_multiprocessor: int = 2048
    warp_size: int = 32

    def __post_init__(self) -> None:
        validate_positive_parameters(
            batch=self.batch,
            atoms=self.atoms,
            multiprocessor_count=self.multiprocessor_count,
            max_threads_per_multiprocessor=self.max_threads_per_multiprocessor,
            warp_size=self.warp_size,
        )


@dataclass(frozen=True, slots=True)
class SmoothLddtDenseConfig:
    block_pairs: int = 128
    tile_atoms: int = 32
    row_block_atoms: int = 32
    accumulate_num_warps: int = 4
    num_warps: int = 1
    aabb_num_warps: int = 2
    finalize_block_items: int = 256

    def __post_init__(self) -> None:
        require_power_of_two("smooth-LDDT dense block_pairs", self.block_pairs)
        require_power_of_two("smooth-LDDT dense tile_atoms", self.tile_atoms)
        require_power_of_two("smooth-LDDT dense row_block_atoms", self.row_block_atoms)
        require_power_of_two("smooth-LDDT dense finalize_block_items", self.finalize_block_items)
        require_num_warps("smooth-LDDT dense accumulate_num_warps", self.accumulate_num_warps)
        require_num_warps("smooth-LDDT dense num_warps", self.num_warps)
        require_num_warps("smooth-LDDT dense aabb_num_warps", self.aabb_num_warps)


@dataclass(frozen=True, slots=True)
class SmoothLddtDensePlan:
    problem: SmoothLddtDenseProblem
    config: SmoothLddtDenseConfig
    pairs_per_batch: int
    accumulate_grid: tuple[int, int, int]
    backward_grid: tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class SmoothLddtDenseSchedule:
    config: SmoothLddtDenseConfig

    @lru_cache(maxsize=1024)  # noqa: B019 - module-owned immutable schedule
    def resolve(self, problem: SmoothLddtDenseProblem) -> SmoothLddtDensePlan:
        return _make_smooth_lddt_dense_plan(problem, self.config)


@dataclass(frozen=True, slots=True)
class SmoothLddtMaskProblem:
    batch: int
    atoms: int
    truth_batched: bool
    dtype: torch.dtype | None = None

    def __post_init__(self) -> None:
        require_shape((self.batch >= 0) & (self.atoms >= 0), "smooth-LDDT batch and atom counts must be nonnegative")


@dataclass(frozen=True, slots=True)
class SmoothLddtMaskConfig:
    block_pairs: int = 1024
    row_block_atoms: int = 32
    block_rows: int = 1
    num_warps: int = 2
    summary_tiles: int = 4
    summary_num_warps: int = 1

    def __post_init__(self) -> None:
        require_power_of_two("smooth-LDDT mask block_pairs", self.block_pairs)
        require_power_of_two("smooth-LDDT mask row_block_atoms", self.row_block_atoms)
        require_power_of_two("smooth-LDDT mask block_rows", self.block_rows)
        require_num_warps("smooth-LDDT mask num_warps", self.num_warps)
        require_power_of_two("smooth-LDDT mask summary_tiles", self.summary_tiles)
        require_num_warps("smooth-LDDT mask summary_num_warps", self.summary_num_warps)


@dataclass(frozen=True, slots=True)
class SmoothLddtMaskPlan:
    problem: SmoothLddtMaskProblem
    config: SmoothLddtMaskConfig
    sample_block: int
    forward_grid: tuple[int]
    finalize_grid: tuple[int]
    backward_grid: tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class SmoothLddtMaskSchedule:
    config: SmoothLddtMaskConfig

    @lru_cache(maxsize=1024)  # noqa: B019 - module-owned immutable schedule
    def resolve(self, problem: SmoothLddtMaskProblem) -> SmoothLddtMaskPlan:
        return _make_smooth_lddt_mask_plan(problem, self.config)


@dataclass(frozen=True, slots=True)
class SmoothLddtPairDistanceProblem:
    batch: int
    atoms: int
    pairs: int
    unbatched: bool

    def __post_init__(self) -> None:
        require_shape((self.batch >= 0) & (self.atoms >= 0), "smooth-LDDT batch and atom counts must be nonnegative")
        require_shape(self.pairs >= 0, "smooth-LDDT pair count must be non-negative")
        if self.unbatched and self.batch != 1:
            raise ValueError("an unbatched pair-distance problem must have batch 1")


@dataclass(frozen=True, slots=True)
class SmoothLddtPairDistanceConfig:
    forward_block_pairs: int = 512
    backward_block_pairs: int = 128
    backward_block_rows: int = 1
    num_warps: int = 4

    def __post_init__(self) -> None:
        require_power_of_two("smooth-LDDT pair-distance forward_block_pairs", self.forward_block_pairs)
        require_power_of_two("smooth-LDDT pair-distance backward_block_pairs", self.backward_block_pairs)
        require_power_of_two("smooth-LDDT pair-distance backward_block_rows", self.backward_block_rows)
        require_num_warps("smooth-LDDT pair-distance num_warps", self.num_warps)


@dataclass(frozen=True, slots=True)
class SmoothLddtPairDistanceForwardPlan:
    problem: SmoothLddtPairDistanceProblem
    config: SmoothLddtPairDistanceConfig
    total_pairs: int
    output_shape: tuple[int, ...]
    forward_grid: tuple[int] | None
    forward_wide_offsets: bool


@dataclass(frozen=True, slots=True)
class SmoothLddtPairDistancePlan:
    forward: SmoothLddtPairDistanceForwardPlan
    backward_grid: tuple[int, int, int] | None
    backward_wide_offsets: bool
    inversion_dtype: torch.dtype
    backward_block_rows: int = 1


@dataclass(frozen=True, slots=True)
class SmoothLddtPairDistanceSchedule:
    config: SmoothLddtPairDistanceConfig

    @lru_cache(maxsize=1024)  # noqa: B019 - module-owned immutable schedule
    def resolve_forward(self, problem: SmoothLddtPairDistanceProblem) -> SmoothLddtPairDistanceForwardPlan:
        total_pairs = problem.batch * problem.pairs
        output_shape = (problem.pairs,) if problem.unbatched else (problem.batch, problem.pairs)
        block = self.config.forward_block_pairs
        grid = None if total_pairs == 0 else (ceil_div(total_pairs, block),)
        coordinate_padding = 0 if problem.unbatched else (block - 1) * problem.atoms * 3
        wide_offsets = grid is not None and _needs_wide_offsets(
            _padded_program_offset_upper_bound(total_pairs, block),
            2 * problem.pairs - 1,
            problem.batch * problem.atoms * 3 - 1 + coordinate_padding,
        )
        return SmoothLddtPairDistanceForwardPlan(problem, self.config, total_pairs, output_shape, grid, wide_offsets)

    @lru_cache(maxsize=1024)  # noqa: B019 - module-owned immutable schedule
    def resolve(self, problem: SmoothLddtPairDistanceProblem) -> SmoothLddtPairDistancePlan:
        forward = self.resolve_forward(problem)
        rows = self.config.backward_block_rows
        inversion_dtype = _inversion_dtype(problem.atoms, problem.pairs)
        if forward.forward_grid is None:
            return SmoothLddtPairDistancePlan(forward, None, False, inversion_dtype)
        backward_grid = feature_grid(ceil_div(problem.atoms, rows), min(problem.batch, MAX_FEATURE_TILES))
        coordinate_last = problem.batch * problem.atoms * 3 - 1
        wide_offsets = _needs_wide_offsets(
            coordinate_last,
            2 * problem.pairs - 1,
            2 * problem.pairs + self.config.backward_block_pairs - 2,
            problem.atoms,
            forward.total_pairs - 1,
        )
        return SmoothLddtPairDistancePlan(forward, backward_grid, wide_offsets, inversion_dtype, rows)


@dataclass(frozen=True, slots=True)
class SmoothLddtSparseProblem:
    batch: int
    atoms: int
    pairs: int
    truth_batched: bool

    def __post_init__(self) -> None:
        require_shape((self.batch >= 0) & (self.atoms >= 0), "smooth-LDDT batch and atom counts must be nonnegative")
        require_shape(self.pairs >= 0, "smooth-LDDT sparse pair count must be non-negative")


@dataclass(frozen=True, slots=True)
class SmoothLddtSparseConfig:
    forward_block_pairs: int = 512
    backward_block_pairs: int = 128
    truth_backward_block_pairs: int = 256
    backward_block_rows: int = 1
    backward_block_samples: int = 4
    num_warps: int = 4

    def __post_init__(self) -> None:
        require_power_of_two("smooth-LDDT sparse forward_block_pairs", self.forward_block_pairs)
        require_power_of_two("smooth-LDDT sparse backward_block_pairs", self.backward_block_pairs)
        require_power_of_two("smooth-LDDT sparse truth_backward_block_pairs", self.truth_backward_block_pairs)
        require_power_of_two("smooth-LDDT sparse backward_block_rows", self.backward_block_rows)
        require_power_of_two("smooth-LDDT sparse backward_block_samples", self.backward_block_samples)
        require_num_warps("smooth-LDDT sparse num_warps", self.num_warps)


@dataclass(frozen=True, slots=True)
class SmoothLddtSparsePlan:
    problem: SmoothLddtSparseProblem
    config: SmoothLddtSparseConfig
    total_pairs: int
    true_batch_stride: int
    forward_grid: tuple[int] | None
    truth_backward_grid: tuple[int] | None
    finalize_grid: tuple[int] | None
    backward_grid: tuple[int, int, int] | None
    forward_wide_offsets: bool
    backward_order_wide: bool
    inversion_dtype: torch.dtype
    backward_block_rows: int = 1
    backward_block_samples: int = 1


@dataclass(frozen=True, slots=True)
class SmoothLddtSparseSchedule:
    config: SmoothLddtSparseConfig

    @lru_cache(maxsize=1024)  # noqa: B019 - module-owned immutable schedule
    def resolve(self, problem: SmoothLddtSparseProblem) -> SmoothLddtSparsePlan:
        return _make_smooth_lddt_sparse_plan(problem, self.config)


@dataclass(frozen=True, slots=True)
class SmoothLddtSparseCoordsProblem:
    batch: int
    atoms: int
    pairs: int
    truth_batched: bool

    def __post_init__(self) -> None:
        require_shape((self.batch >= 0) & (self.atoms >= 0), "smooth-LDDT batch and atom counts must be nonnegative")
        require_shape(self.pairs >= 0, "smooth-LDDT sparse-coordinate pair count must be non-negative")


@dataclass(frozen=True, slots=True)
class SmoothLddtSparseCoordsPlan:
    pair_distance_plan: SmoothLddtPairDistancePlan
    sparse_loss_plan: SmoothLddtSparsePlan


@dataclass(frozen=True, slots=True)
class SmoothLddtSparseCoordsSchedule:
    pair_distance_schedule: SmoothLddtPairDistanceSchedule
    sparse_loss_schedule: SmoothLddtSparseSchedule

    @lru_cache(maxsize=1024)  # noqa: B019 - module-owned immutable schedule
    def resolve(self, problem: SmoothLddtSparseCoordsProblem) -> SmoothLddtSparseCoordsPlan:
        pair_problem = SmoothLddtPairDistanceProblem(
            problem.batch if problem.truth_batched else 1,
            problem.atoms,
            problem.pairs,
            not problem.truth_batched,
        )
        sparse_problem = SmoothLddtSparseProblem(
            problem.batch,
            problem.atoms,
            problem.pairs,
            problem.truth_batched,
        )
        return SmoothLddtSparseCoordsPlan(
            self.pair_distance_schedule.resolve(pair_problem),
            self.sparse_loss_schedule.resolve(sparse_problem),
        )


def _shared_sample_block(samples: int) -> int:
    if samples % 4 == 0:
        return 4
    if samples % 2 == 0:
        return 2
    return 1


def _dense_finalize_num_warps(block_size: int) -> int:
    if block_size >= 256:
        return 4
    if block_size >= 64:
        return 2
    return 1


@dataclass(frozen=True, slots=True)
class SmoothLddtDenseRule:
    config: SmoothLddtDenseSchedule
    min_atoms: int = 0
    fill_wave: bool = False
    dtypes: tuple[torch.dtype, ...] | None = None

    def can_implement(self, problem: SmoothLddtDenseProblem) -> bool:
        return self.dtypes is None or problem.dtype in self.dtypes

    def is_preferred(self, problem: SmoothLddtDenseProblem) -> bool:
        if not self.can_implement(problem) or problem.atoms < self.min_atoms:
            return False
        if self.fill_wave:
            cfg = self.config.config
            if problem.atoms * problem.atoms <= cfg.block_pairs:
                return False
            ctas_per_sm = problem.max_threads_per_multiprocessor // (cfg.num_warps * problem.warp_size)
            tiles = ceil_div(problem.atoms * problem.atoms, cfg.block_pairs) * problem.batch
            if ctas_per_sm <= 0 or tiles < problem.multiprocessor_count * ctas_per_sm:
                return False
        return True


@dataclass(frozen=True, slots=True)
class SmoothLddtMaskRule:
    config: SmoothLddtMaskSchedule
    min_atoms: int = 0
    dtypes: tuple[torch.dtype, ...] | None = None

    def can_implement(self, problem: SmoothLddtMaskProblem) -> bool:
        return self.dtypes is None or problem.dtype in self.dtypes

    def is_preferred(self, problem: SmoothLddtMaskProblem) -> bool:
        return self.can_implement(problem) and problem.atoms >= self.min_atoms


@dataclass(frozen=True, slots=True)
class SmoothLddtPairDistanceRule:
    config: SmoothLddtPairDistanceSchedule
    min_pairs: int = 0

    def can_implement(self, problem: SmoothLddtPairDistanceProblem) -> bool:
        del problem
        return True

    def is_preferred(self, problem: SmoothLddtPairDistanceProblem) -> bool:
        return problem.pairs >= self.min_pairs


@dataclass(frozen=True, slots=True)
class SmoothLddtSparseRule:
    config: SmoothLddtSparseSchedule
    min_pairs: int = 0

    def can_implement(self, problem: SmoothLddtSparseProblem) -> bool:
        del problem
        return True

    def is_preferred(self, problem: SmoothLddtSparseProblem) -> bool:
        return problem.pairs >= self.min_pairs


def _make_smooth_lddt_dense_plan(
    problem: SmoothLddtDenseProblem,
    config: SmoothLddtDenseConfig,
) -> SmoothLddtDensePlan:
    pairs_per_batch = problem.atoms * problem.atoms
    return SmoothLddtDensePlan(
        problem=problem,
        config=config,
        pairs_per_batch=pairs_per_batch,
        accumulate_grid=feature_grid(ceil_div(pairs_per_batch, config.block_pairs), problem.batch),
        backward_grid=feature_grid(problem.atoms, problem.batch),
    )


def _make_smooth_lddt_mask_plan(
    problem: SmoothLddtMaskProblem,
    config: SmoothLddtMaskConfig,
) -> SmoothLddtMaskPlan:
    sample_block = 1 if problem.truth_batched else _shared_sample_block(problem.batch)
    backward_batches = min(problem.batch, MAX_FEATURE_TILES) if problem.truth_batched else 1
    return SmoothLddtMaskPlan(
        problem=problem,
        config=config,
        sample_block=sample_block,
        forward_grid=(problem.atoms * (problem.batch // sample_block),),
        finalize_grid=(1,),
        backward_grid=feature_grid(ceil_div(problem.atoms, config.block_rows), max(1, backward_batches)),
    )


def _make_smooth_lddt_sparse_plan(
    problem: SmoothLddtSparseProblem,
    config: SmoothLddtSparseConfig,
) -> SmoothLddtSparsePlan:
    total_pairs = problem.batch * problem.pairs
    backward_rows = config.backward_block_rows
    block_samples = min(config.backward_block_samples, next_power_of_two(max(1, problem.batch)))
    true_batch_stride = problem.pairs if problem.truth_batched else 0
    if total_pairs == 0:
        return SmoothLddtSparsePlan(
            problem,
            config,
            total_pairs,
            true_batch_stride,
            None,
            None,
            None,
            None,
            False,
            False,
            _inversion_dtype(problem.atoms, problem.pairs),
        )
    coordinate_padding = (config.forward_block_pairs - 1) * problem.atoms * 3
    padded_pair = _padded_program_offset_upper_bound(total_pairs, config.forward_block_pairs)
    truth_items = total_pairs if problem.truth_batched else problem.pairs
    return SmoothLddtSparsePlan(
        problem=problem,
        config=config,
        total_pairs=total_pairs,
        true_batch_stride=true_batch_stride,
        forward_grid=(ceil_div(total_pairs, config.forward_block_pairs),),
        truth_backward_grid=(ceil_div(truth_items, config.truth_backward_block_pairs),),
        finalize_grid=(1,),
        backward_grid=feature_grid(
            ceil_div(problem.atoms, backward_rows), min(ceil_div(problem.batch, block_samples), MAX_FEATURE_TILES)
        ),
        forward_wide_offsets=_needs_wide_offsets(
            padded_pair,
            2 * problem.pairs - 1,
            problem.batch * problem.atoms * 3 - 1 + coordinate_padding,
            padded_pair if problem.truth_batched else problem.pairs - 1,
        ),
        backward_order_wide=(2 * problem.pairs + config.backward_block_pairs - 2 > INT32_MAX),
        inversion_dtype=_inversion_dtype(problem.atoms, problem.pairs),
        backward_block_rows=backward_rows,
        backward_block_samples=block_samples,
    )


def _padded_program_offset_upper_bound(items: int, block_size: int) -> int:
    return items + block_size - 2


def _needs_wide_offsets(*max_offsets: int) -> bool:
    return max(max_offsets) > INT32_MAX


def _inversion_dtype(atoms: int, pairs: int) -> torch.dtype:
    return torch.int32 if atoms <= INT32_MAX and 2 * pairs <= INT32_MAX else torch.int64
