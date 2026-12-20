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
from torch import Tensor

from oops.core._math import _ceil_div
from oops.runtime import CUDA_MAX_GRID_X, cuda_device_caps, cuda_device_context

from .contraction import _contraction_backward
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
        tiles_per_row = _ceil_div(problem.channels_out, config.block_output) * _ceil_div(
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

        _tensor_product_forward[(min(programs, CUDA_MAX_GRID_X),)](
            features,
            basis,
            radial_weights,
            row_offsets,
            scratch,
            counters,
            out,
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
            block_output=config.block_output,
            block_reduction=config.block_k,
            block_degree=config.block_dim,
            num_warps=config.backward_num_warps,
            row_offsets=row_offsets,
        )
