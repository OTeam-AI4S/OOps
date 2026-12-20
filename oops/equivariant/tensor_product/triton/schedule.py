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

import torch

from oops.core._math import _ceil_div, _next_power_of_two, _require_power_of_two
from oops.runtime import CUDA_MAX_GRID_X, is_compiling
from oops.runtime.tiles import _require_num_warps


@dataclass(frozen=True, slots=True)
class TensorProductConfig:

    block_channels: int
    block_in_dim: int
    block_output: int
    block_k: int
    block_dim: int
    forward_num_warps: int
    grad_features_basis_num_warps: int
    grad_radial_num_warps: int
    merge_block_output: int = 64
    merge_num_warps: int = 4

    def __post_init__(self) -> None:
        for name, value in (
            ("block_channels", self.block_channels),
            ("block_in_dim", self.block_in_dim),
            ("block_output", self.block_output),
            ("block_k", self.block_k),
            ("block_dim", self.block_dim),
            ("merge_block_output", self.merge_block_output),
        ):
            _require_power_of_two(f"weighted tensor-product {name}", value)
        for value in (
            self.forward_num_warps,
            self.grad_features_basis_num_warps,
            self.grad_radial_num_warps,
            self.merge_num_warps,
        ):
            _require_num_warps("weighted tensor-product num_warps", value)


@dataclass(frozen=True, slots=True)
class WeightedTensorProductProblem:

    edges: int
    channels_in: int
    dim_in: int
    num_basis: int
    dim_out: int
    channels_out: int
    out_segments: int
    dtype: torch.dtype


@dataclass(frozen=True, slots=True)
class WeightedTensorProductPlan:
    problem: WeightedTensorProductProblem
    config: TensorProductConfig
    input_precision: str
    forward_segment_parts: int = 1
    merge_grid: tuple[int, ...] | None = None


def _resolve_weighted_tensor_product_plan(
    problem: WeightedTensorProductProblem,
    config: TensorProductConfig,
    input_precision: str,
) -> WeightedTensorProductPlan:
    tile = replace(
        config,
        block_k=min(config.block_k, max(16, _next_power_of_two(max(1, problem.channels_in * problem.num_basis)))),
    )
    parts = _forward_segment_parts(problem, tile)
    if parts == 1:
        return WeightedTensorProductPlan(problem, tile, input_precision)
    output_features = problem.channels_out * problem.dim_out
    merge_grid = (min(problem.out_segments * _ceil_div(output_features, tile.merge_block_output), CUDA_MAX_GRID_X),)
    return WeightedTensorProductPlan(problem, tile, input_precision, parts, merge_grid)


def _forward_segment_parts(problem: WeightedTensorProductProblem, tile: TensorProductConfig) -> int:
    if is_compiling() or isinstance(problem.edges, torch.SymInt) or isinstance(problem.out_segments, torch.SymInt):
        return 1
    if not problem.out_segments:
        return 1
    average_edges = problem.edges // problem.out_segments
    output_tiles = _ceil_div(problem.channels_out, tile.block_output) * _ceil_div(problem.dim_out, tile.block_dim)
    programs = problem.out_segments * output_tiles
    if average_edges < 256 or programs >= 128:
        return 1
    parts = min(32, 1 << ((average_edges // 64).bit_length() - 1))
    while parts > 1 and (programs * (parts // 2) >= 128 or programs * parts > CUDA_MAX_GRID_X):
        parts //= 2
    return parts
