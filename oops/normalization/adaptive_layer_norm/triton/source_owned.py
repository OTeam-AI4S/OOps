# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from oops.core import TargetDescriptor
from oops.core.math import ceil_div, next_power_of_two
from oops.runtime import MIN_DOT_BLOCK

from ...layer_norm.triton.backend import LAYER_NORM_STATE_FIELDS
from .profiles import select_adaptive_backward_config
from .schedule import (
    AdaptiveLayerNormBackwardConfig,
    AdaptiveLayerNormBinding,
    AdaptiveLayerNormProblem,
    ProjectionConfig,
    ProjectionPlan,
    _make_projection_plan,
    _sample_grid,
)


def _forward_plan(
    problem: AdaptiveLayerNormProblem, config: ProjectionConfig, shared_memory_bytes: int
) -> ProjectionPlan:
    return _make_projection_plan(problem, config, shared_memory_bytes, weight_operands=2)


Needs = tuple[bool, bool, bool, bool, bool]


@dataclass(frozen=True, slots=True)
class CompactPlan:
    problem: AdaptiveLayerNormProblem
    forward: ProjectionPlan
    needs: Needs
    shared_conditioning: bool
    sample_size: int
    query_size: int
    block_rows: int
    block_channels: int
    conditioning_block_rows: int
    conditioning_block_channels: int
    backward: AdaptiveLayerNormBackwardConfig
    cache_elements: int
    logit_offset: int
    input_rstd_offset: int
    conditioning_mean_offset: int
    conditioning_rstd_offset: int


@lru_cache(maxsize=1024)
def _training_plan(binding: AdaptiveLayerNormBinding, needs: Needs, target: TargetDescriptor) -> CompactPlan:
    problem = binding.problem
    assert problem is not None and binding.broadcast is not None and binding.forward is not None
    backward_cfg = select_adaptive_backward_config(problem, target)
    shared_conditioning, sample_size, query_size = binding.broadcast
    rows, conditioning_rows = problem.num_rows, problem.conditioning_num_rows
    logit_offset = LAYER_NORM_STATE_FIELDS * rows
    input_rstd_offset = rows
    mean_offset = logit_offset + conditioning_rows * problem.hidden_size
    has_projection = problem.conditioning_size != 0
    statistics_rows = conditioning_rows if has_projection and (needs[1] or needs[4]) else 0
    rstd_offset = mean_offset + statistics_rows
    block_channels = binding.forward.input_block
    conditioning_block_channels = binding.forward.conditioning_block
    return CompactPlan(
        problem=problem,
        forward=binding.forward,
        needs=needs,
        shared_conditioning=shared_conditioning,
        sample_size=sample_size,
        query_size=query_size,
        block_rows=min(backward_cfg.max_block_rows, max(1, backward_cfg.tile_elements // block_channels)),
        block_channels=block_channels,
        conditioning_block_rows=min(
            backward_cfg.max_block_rows, max(1, backward_cfg.tile_elements // conditioning_block_channels)
        ),
        conditioning_block_channels=conditioning_block_channels,
        backward=backward_cfg,
        cache_elements=mean_offset + LAYER_NORM_STATE_FIELDS * statistics_rows,
        logit_offset=logit_offset,
        input_rstd_offset=input_rstd_offset,
        conditioning_mean_offset=mean_offset,
        conditioning_rstd_offset=rstd_offset,
    )


def _source_grid(
    plan: ProjectionPlan, conditioning_rows: int, sample_size: int, multiprocessors: int
) -> tuple[tuple[int, int, int], int, int]:
    # Limit the dot tile to the available rows on a short final page.
    block_rows = plan.block_rows
    if conditioning_rows < block_rows:
        block_rows = max(MIN_DOT_BLOCK, next_power_of_two(conditioning_rows))
    source_tiles = ceil_div(conditioning_rows, block_rows)
    span, groups = _sample_grid(sample_size, source_tiles * plan.channel_tiles, multiprocessors)
    return (source_tiles, plan.channel_tiles, groups), span if groups > 1 else 0, block_rows
