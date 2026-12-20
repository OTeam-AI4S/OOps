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

from oops.core import select_target_profile
from oops.core._math import _ceil_div
from oops.runtime import CUDA_MAX_GRID_X, cuda_device_caps, cuda_device_context

from . import kernel
from .contraction import _contraction_backward
from .contraction_forward import _tensor_product_forward
from .profiles import WEIGHTED_TENSOR_PRODUCT_FALLBACK, WEIGHTED_TENSOR_PRODUCT_TARGETS
from .schedule import WeightedTensorProductPlan, WeightedTensorProductProblem, _resolve_weighted_tensor_product_plan


def _resolve_plan(
    features: Tensor, basis: Tensor, channels_out: int, out_segments: int, input_precision: str, dtype: torch.dtype
) -> WeightedTensorProductPlan:
    # The same tile governs forward and VJP. Cache only concrete launch metadata.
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
    config = select_target_profile(
        WEIGHTED_TENSOR_PRODUCT_FALLBACK, target=cuda_device_caps(device), profiles=WEIGHTED_TENSOR_PRODUCT_TARGETS
    )
    return _resolve_weighted_tensor_product_plan(problem, config, input_precision)


def _launch_forward(
    features: Tensor,
    basis: Tensor,
    radial_weights: Tensor,
    row_offsets: Tensor,
    out: Tensor,
    inferred_segments: int,
    plan: WeightedTensorProductPlan,
) -> None:
    p, c = plan.problem, plan.config
    output_features = p.channels_out * p.dim_out
    parts = plan.forward_segment_parts
    adaptive = _long_forward_geometry(plan, inferred_segments)
    buckets, adaptive_parts = (0, 1) if adaptive is None else adaptive
    adaptive_partial = (
        torch.empty((buckets * adaptive_parts, output_features), device=features.device, dtype=torch.float32)
        if adaptive
        else out
    )
    partial = (
        torch.empty((p.out_segments * parts, output_features), device=features.device, dtype=torch.float32)
        if parts > 1
        else out
    )
    slots = p.out_segments + buckets * adaptive_parts if adaptive else p.out_segments * parts
    programs = slots * _ceil_div(p.channels_out, c.block_output) * _ceil_div(p.dim_out, c.block_dim)
    _tensor_product_forward[(min(programs, CUDA_MAX_GRID_X),)](
        features,
        basis,
        radial_weights,
        row_offsets,
        partial,
        inferred_segments,
        p.edges,
        *features.stride(),
        *basis.stride(),
        *radial_weights.stride(),
        p.channels_in,
        p.dim_in,
        p.num_basis,
        p.channels_out,
        p.dim_out,
        c.block_output,
        c.block_k,
        c.block_dim,
        plan.input_precision,
        parts,
        adaptive_partial,
        p.out_segments,
        8192 if adaptive else 0,
        adaptive_parts,
        True,
        num_warps=c.forward_num_warps,
    )
    if plan.merge_grid is not None:
        kernel._weighted_tensor_product_merge[plan.merge_grid](
            partial, out, output_features, p.out_segments, parts, c.merge_block_output, num_warps=c.merge_num_warps
        )
    if adaptive:
        _finish_long_forward(adaptive_partial, out, row_offsets, plan, inferred_segments, buckets, adaptive_parts)


def _long_forward_geometry(plan: WeightedTensorProductPlan, inferred_segments: int) -> tuple[int, int] | None:
    problem = plan.problem
    if plan.forward_segment_parts != 1 or inferred_segments == 0 or problem.edges < 8192:
        return None
    buckets = problem.edges // 8192
    parts = 256
    output_features = problem.channels_out * problem.dim_out
    while parts > 1 and (
        problem.out_segments + buckets * parts > CUDA_MAX_GRID_X or buckets * parts * output_features * 4 > 16 << 20
    ):
        parts //= 2
    return (buckets, parts) if parts > 1 else None


def _finish_long_forward(
    partial: Tensor,
    out: Tensor,
    row_offsets: Tensor,
    plan: WeightedTensorProductPlan,
    inferred_segments: int,
    buckets: int,
    parts: int,
) -> None:
    features = plan.problem.channels_out * plan.problem.dim_out
    kernel._weighted_tensor_product_long_merge[(min(buckets * ((features + 15) // 16), CUDA_MAX_GRID_X),)](
        partial, out, row_offsets, plan.problem.edges, inferred_segments, features, parts, 16, 8192, num_warps=4
    )


def _run_backward(
    upstream,
    features,
    basis,
    radial_weights,
    row_offsets,
    segment_ids,
    plan,
    *,
    need_grad_features,
    need_grad_basis,
    need_grad_radial,
):
    with cuda_device_context(features.device):
        c = plan.config
        return _contraction_backward(
            upstream,
            features,
            basis,
            radial_weights,
            segment_ids,
            plan.input_precision,
            (need_grad_features, need_grad_basis, need_grad_radial),
            segmented=True,
            block_channels=c.block_channels,
            block_input=c.block_in_dim,
            block_output=c.block_output,
            block_reduction=c.block_k,
            block_degree=c.block_dim,
            feature_num_warps=c.grad_features_basis_num_warps,
            weight_num_warps=c.grad_radial_num_warps,
            row_offsets=row_offsets,
        )
