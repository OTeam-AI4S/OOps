# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import torch

from oops.core import LaunchProfile, select_launch_config, validate_positive_parameters
from oops.core.math import next_power_of_two, require_power_of_two
from oops.runtime import is_compiling
from oops.runtime.tiles import require_num_warps


@dataclass(frozen=True, slots=True)
class TensorProductConfig:
    block_output: int = 32
    block_k: int = 64
    block_dim: int = 16
    fragment_edges: int = 64
    forward_num_warps: int = 4
    backward_num_warps: int = 4
    backward_num_stages: int = 3
    backward_block_output: int | None = None
    backward_block_k: int | None = None
    shared_weight_waves: int = 8
    shared_weight_block_output: int | None = None

    def __post_init__(self) -> None:
        validate_positive_parameters(
            block_output=self.block_output,
            block_k=self.block_k,
            block_dim=self.block_dim,
            fragment_edges=self.fragment_edges,
            forward_num_warps=self.forward_num_warps,
            backward_num_warps=self.backward_num_warps,
            backward_num_stages=self.backward_num_stages,
            shared_weight_waves=self.shared_weight_waves,
        )
        for name, value in (
            ("block_output", self.block_output),
            ("block_k", self.block_k),
            ("block_dim", self.block_dim),
            ("fragment_edges", self.fragment_edges),
            ("backward_block_output", self.backward_block_output),
            ("backward_block_k", self.backward_block_k),
            ("shared_weight_block_output", self.shared_weight_block_output),
        ):
            if value is not None:
                require_power_of_two(f"weighted tensor-product {name}", value)
        for value in (self.forward_num_warps, self.backward_num_warps):
            require_num_warps("weighted tensor-product num_warps", value)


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
class WeightedTensorProductRule:
    config: TensorProductConfig
    max_reduction: int | None = None
    max_output: int | None = None

    def can_implement(self, problem: WeightedTensorProductProblem) -> bool:
        del problem
        return True

    def is_preferred(self, problem: WeightedTensorProductProblem) -> bool:
        if self.max_output is not None and problem.channels_out > self.max_output:
            return False
        if self.max_reduction is not None and (problem.channels_in * problem.num_basis) > self.max_reduction:
            return False
        return True


@dataclass(frozen=True, slots=True)
class WeightedTensorProductPlan:
    problem: WeightedTensorProductProblem
    config: TensorProductConfig
    input_precision: str


@dataclass(frozen=True, slots=True)
class WeightedTensorProductSchedule:
    profile: LaunchProfile[WeightedTensorProductProblem, TensorProductConfig]

    def select_config(self, problem: WeightedTensorProductProblem) -> TensorProductConfig:
        if is_compiling():
            return _fit_weighted_config(select_launch_config(problem, self.profile), problem)
        return _select_cached_weighted_config(
            self.profile,
            problem.channels_in,
            problem.num_basis,
            problem.channels_out,
            problem.dim_out,
        )

    def resolve(self, problem: WeightedTensorProductProblem, input_precision: str) -> WeightedTensorProductPlan:
        return WeightedTensorProductPlan(
            problem=problem,
            config=self.select_config(problem),
            input_precision=input_precision,
        )


def _fit_weighted_config(config: TensorProductConfig, problem: WeightedTensorProductProblem) -> TensorProductConfig:
    # Trim the output tile to the representation and keep at least one
    # accumulator per lane. The radial reduction keeps its profile tile.
    width = max(8, next_power_of_two(problem.channels_out))
    outputs = min(config.block_output, width)
    shared = config.shared_weight_block_output
    degree = min(config.block_dim, max(4, next_power_of_two(problem.dim_out)))
    return replace(
        config,
        block_output=outputs,
        shared_weight_block_output=min(shared, width) if shared is not None else None,
        block_dim=degree,
        forward_num_warps=min(config.forward_num_warps, outputs * degree // 32),
    )


@lru_cache(maxsize=512)
def _select_cached_weighted_config(
    profile: LaunchProfile[WeightedTensorProductProblem, TensorProductConfig],
    channels_in: int,
    num_basis: int,
    channels_out: int,
    dim_out: int,
) -> TensorProductConfig:
    problem = WeightedTensorProductProblem(
        edges=1,
        channels_in=channels_in,
        dim_in=1,
        num_basis=num_basis,
        dim_out=dim_out,
        channels_out=channels_out,
        out_segments=1,
        dtype=torch.float32,
    )
    return _fit_weighted_config(select_launch_config(problem, profile), problem)
