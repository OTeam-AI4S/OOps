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

from oops.core import TargetDescriptor
from oops.core._math import _ceil_div

from ...layer_norm.triton.backend import LAYER_NORM_STATE_FIELDS
from ...layer_norm.triton.schedule import LayerNormProblem
from .profiles import select_adaptive_backward_config
from .schedule import (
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
    num_warps: int
    max_partial_blocks: int
    projection_tile: int
    projection_num_warps: int
    parameter_block: int
    parameter_num_warps: int
    cache_elements: int
    logit_offset: int
    input_rstd_offset: int
    conditioning_mean_offset: int
    conditioning_rstd_offset: int
    multiprocessors: int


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
    block_channels = LayerNormProblem(rows, problem.hidden_size, problem.dtype).block_columns
    conditioning_block_channels = (
        LayerNormProblem(conditioning_rows, problem.conditioning_size, problem.dtype).block_columns
        if has_projection
        else 1
    )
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
        num_warps=backward_cfg.num_warps,
        max_partial_blocks=backward_cfg.max_partial_blocks,
        projection_tile=backward_cfg.projection_tile,
        projection_num_warps=backward_cfg.projection_num_warps,
        parameter_block=backward_cfg.parameter_block,
        parameter_num_warps=backward_cfg.parameter_num_warps,
        cache_elements=mean_offset + LAYER_NORM_STATE_FIELDS * statistics_rows,
        logit_offset=logit_offset,
        input_rstd_offset=input_rstd_offset,
        conditioning_mean_offset=mean_offset,
        conditioning_rstd_offset=rstd_offset,
        multiprocessors=target.resources.multiprocessor_count or 1,
    )


def _source_grid(
    plan: ProjectionPlan, conditioning_rows: int, sample_size: int, multiprocessors: int
) -> tuple[tuple[int, int, int], int]:
    source_tiles = _ceil_div(conditioning_rows, plan.block_rows)
    span, groups = _sample_grid(sample_size, source_tiles * plan.channel_tiles, multiprocessors)
    return (source_tiles, plan.channel_tiles, groups), span if groups > 1 else 0
