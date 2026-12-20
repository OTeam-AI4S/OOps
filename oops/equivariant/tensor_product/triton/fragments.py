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

from functools import lru_cache

import torch
import triton
import triton.language as tl
from torch import Tensor

from oops.core._math import _ceil_div, _next_power_of_two
from oops.runtime import CUDA_MAX_GRID_X

from .contraction_forward import _tensor_product_forward
from .schedule import WeightedTensorProductPlan

_WORKSPACE_BYTES = 16 << 20
_FRAGMENT_EDGE_FLOOR = 32
_PROJECTION_STEPS_PER_FRAGMENT = 256
_MERGE_FRAGMENTS = 16


@lru_cache(maxsize=1024)
def _fragment_geometry(
    edges: int, rows: int, output_features: int, tiles: int, multiprocessors: int, projection_steps: int
) -> tuple[int, int]:
    # Each edge bucket can hold one primary and one continuation. The latter
    # also reserves one pair of int64 merge indices.
    bucket_bytes = 2 * output_features * torch.float32.itemsize + 2 * torch.int64.itemsize
    chunks = max(1, min(4 * multiprocessors // tiles, _WORKSPACE_BYTES // bucket_bytes))
    # Each edge walks the input-degree loop once per reduction tile.
    # Limit that serial work when forming the smallest fragment.
    minimum = _FRAGMENT_EDGE_FLOOR
    while minimum > 1 and minimum * projection_steps > _PROJECTION_STEPS_PER_FRAGMENT:
        minimum //= 2
    fragment_edges = max(minimum, _next_power_of_two(max(1, _ceil_div(edges, chunks))))
    return fragment_edges, max(1, edges // fragment_edges) if rows else 1


@triton.jit
def _merge_fragments(
    scratch,
    output,
    features: tl.constexpr,
    chunks: tl.constexpr,
    block_features: tl.constexpr,
    block_fragments: tl.constexpr,
):
    descriptors = (scratch + 2 * chunks * features).to(tl.pointer_type(tl.int64))
    tiles: tl.constexpr = tl.cdiv(features, block_features)
    for task in range(tl.program_id(0).to(tl.int64), (chunks - 1) * tiles, tl.num_programs(0)):
        end_index = task // tiles
        row = tl.load(descriptors + 2 * end_index)
        if row >= 0:
            first = tl.load(descriptors + 2 * end_index + 1)
            last = end_index + 1
            column = (task % tiles) * block_features + tl.arange(0, block_features)
            total = tl.full((block_features,), 0, tl.float32)
            for packet in range(first, last + 1, block_fragments):
                chunk = packet + tl.arange(0, block_fragments)
                slot = 2 * chunk + (chunk != first).to(tl.int64)
                values = tl.load(
                    scratch + slot[:, None] * features + column[None, :],
                    (chunk <= last)[:, None] & (column < features)[None, :],
                    0,
                )
                total += tl.sum(values, 0)
            tl.store(output + row * features + column, total, column < features)


def _launch_fragment_forward(
    features: Tensor,
    basis: Tensor,
    radial_weights: Tensor,
    row_offsets: Tensor,
    output: Tensor,
    inferred_segments: int,
    plan: WeightedTensorProductPlan,
    multiprocessors: int,
) -> None:
    problem, config = plan.problem, plan.config
    output_features = problem.channels_out * problem.dim_out
    tiles = _ceil_div(problem.channels_out, config.block_output) * _ceil_div(problem.dim_out, config.block_dim)
    projection_steps = _ceil_div(problem.channels_in * problem.num_basis, config.block_k) * problem.dim_in
    fragment_edges, chunks = _fragment_geometry(
        problem.edges, inferred_segments, output_features, tiles, multiprocessors, projection_steps
    )
    if chunks > 1:
        index_slots = (chunks - 1) * 2 * torch.int64.itemsize // torch.float32.itemsize
        scratch = features.new_empty((2 * chunks * output_features + index_slots,), dtype=torch.float32)
    else:
        scratch = output

    programs = (problem.out_segments + chunks - 1) * tiles
    _tensor_product_forward.run(
        features,
        basis,
        radial_weights,
        row_offsets,
        output,
        inferred_segments,
        problem.edges,
        *features.stride(),
        *basis.stride(),
        *radial_weights.stride(),
        problem.channels_in,
        problem.dim_in,
        problem.num_basis,
        problem.channels_out,
        problem.dim_out,
        config.block_output,
        config.block_k,
        config.block_dim,
        plan.input_precision,
        1,
        scratch,
        problem.out_segments,
        0,
        1,
        True,
        fragment_edges=fragment_edges,
        fragment_chunks=chunks,
        search_steps=inferred_segments.bit_length(),
        grid=(min(programs, CUDA_MAX_GRID_X),),
        num_warps=config.forward_num_warps,
        warmup=False,
    )
    if chunks > 1:
        merge_tasks = (chunks - 1) * _ceil_div(output_features, config.merge_block_output)
        _merge_fragments.run(
            scratch,
            output,
            output_features,
            chunks,
            config.merge_block_output,
            _MERGE_FRAGMENTS,
            grid=(min(merge_tasks, CUDA_MAX_GRID_X),),
            num_warps=config.merge_num_warps,
            warmup=False,
        )
