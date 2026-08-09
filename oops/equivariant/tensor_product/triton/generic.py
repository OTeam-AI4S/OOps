# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from functools import lru_cache

import torch
from torch import Tensor

from oops.core.math import ceil_div
from oops.runtime import CUDA_MAX_GRID_X, cuda_device_caps, cuda_device_context

from .contraction import _contraction_backward, _direction_args
from .contraction_forward import _tensor_product_forward
from .profiles import resolve_weighted_schedule
from .schedule import WeightedTensorProductPlan, WeightedTensorProductProblem


def _resolve_plan(
    features: Tensor, basis: Tensor, channels_out: int, out_segments: int, input_precision: str, dtype: torch.dtype
) -> WeightedTensorProductPlan:
    return _cached_plan(
        features.shape[0],
        features.shape[1],
        features.shape[2],
        basis.shape[2],
        basis.shape[3],
        channels_out,
        out_segments,
        dtype,
        features.device,
        input_precision,
    )


@lru_cache(maxsize=1024)
def _cached_plan(
    edges: int,
    channels_in: int,
    dim_in: int,
    num_basis: int,
    dim_out: int,
    channels_out: int,
    out_segments: int,
    dtype: torch.dtype,
    device: torch.device,
    input_precision: str,
) -> WeightedTensorProductPlan:
    problem = WeightedTensorProductProblem(
        edges, channels_in, dim_in, num_basis, dim_out, channels_out, out_segments, dtype
    )
    schedule = resolve_weighted_schedule(cuda_device_caps(device))
    return schedule.resolve(problem, input_precision)


def _run_forward(
    features: Tensor,
    basis: Tensor,
    radial_weights: Tensor,
    row_offsets: Tensor,
    inferred_segments: int,
    plan: WeightedTensorProductPlan,
    *,
    tangents: tuple[Tensor | None, ...] | None = None,
) -> Tensor:
    with cuda_device_context(features.device):
        problem = plan.problem
        config = plan.config
        out = torch.empty(
            (problem.out_segments, problem.channels_out, problem.dim_out),
            device=features.device,
            dtype=problem.dtype,
        )
        if not problem.edges or problem.channels_in * problem.dim_in * problem.num_basis == 0:
            return out.zero_()
        if not out.numel():
            return out

        row_offsets = row_offsets.resolve_neg().contiguous()
        double = problem.dtype == torch.float64
        work_dtype = torch.float64 if double else torch.float32
        output_features = problem.channels_out * problem.dim_out
        tiles_per_row = ceil_div(problem.channels_out, config.block_output) * ceil_div(
            problem.dim_out, config.block_dim
        )
        fragment_chunks = max(1, problem.edges // config.fragment_edges)
        continuation_chunks = fragment_chunks - 1
        scratch = features.new_empty(
            (2 * fragment_chunks * output_features if continuation_chunks else 0,),
            dtype=work_dtype,
        )
        counters = features.new_zeros((continuation_chunks * tiles_per_row,), dtype=torch.int32)
        programs = (problem.out_segments + continuation_chunks) * tiles_per_row
        directions, signs = _direction_args(tangents)

        _tensor_product_forward[(min(programs, CUDA_MAX_GRID_X),)](
            features,
            basis,
            radial_weights,
            row_offsets,
            scratch,
            counters,
            out,
            directions,
            inferred_segments,
            problem.out_segments,
            problem.edges,
            fragment_chunks,
            max(1, inferred_segments.bit_length()),
            *features.stride(),
            *basis.stride(),
            *radial_weights.stride(),
            problem.channels_in,
            problem.dim_in,
            problem.num_basis,
            problem.channels_out,
            problem.dim_out,
            DOUBLE=double,
            NEGATE_FEATURES=features.is_neg(),
            NEGATE_BASIS=basis.is_neg(),
            NEGATE_WEIGHTS=radial_weights.is_neg(),
            DIRECTION_SIGNS=signs,
            SEGMENTED=True,
            INPUT_PRECISION=plan.input_precision,
            BLOCK_OUT=config.block_output,
            BLOCK_K=config.block_k,
            BLOCK_DIM=config.block_dim,
            FRAGMENT_EDGES=config.fragment_edges,
            num_warps=config.forward_num_warps,
        )
        return out


def _run_backward(
    upstream: Tensor,
    features: Tensor,
    basis: Tensor,
    radial_weights: Tensor | None,
    row_offsets: Tensor,
    segment_ids: Tensor | None,
    plan: WeightedTensorProductPlan,
    *,
    need_grad_features: bool,
    need_grad_basis: bool,
    need_grad_radial: bool,
    tangents: tuple[Tensor | None, ...] | None = None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    with cuda_device_context(features.device):
        config = plan.config
        return _contraction_backward(
            upstream,
            features,
            basis,
            radial_weights,
            segment_ids,
            plan.input_precision,
            (need_grad_features, need_grad_basis, need_grad_radial),
            segmented=True,
            block_output=config.backward_block_output or config.block_output,
            block_reduction=config.backward_block_k or config.block_k,
            block_degree=config.block_dim,
            num_warps=config.backward_num_warps,
            num_stages=config.backward_num_stages,
            row_offsets=row_offsets,
            tangents=tangents,
        )
