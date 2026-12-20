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

import torch
from torch import Tensor

from oops.core._math import _ceil_div
from oops.runtime import (
    CUDA_MAX_GRID_X,
    captured_native_matmul_precision_state,
    cuda_device_caps,
    cuda_device_context,
    is_external_fake,
    require_native_matmul_precision_state,
    require_triton_dot_precision,
    triton_dot_precision,
    triton_matmul_domain,
)

from .contraction import _contraction_backward
from .contraction_forward import _tensor_product_forward
from .profiles import resolve_weighted_schedule
from .schedule import WeightedTensorProductProblem

_REQUIRED_FEATURE = {
    torch.float16: "tensor_core",
    torch.bfloat16: "bf16_tensor_core",
    torch.float32: "tf32_tensor_core",
}


def _dense_precision(features: Tensor, *, prepared_dtype: torch.dtype | None = None) -> tuple[str, int] | None:
    dtype = features.dtype if prepared_dtype is None else prepared_dtype
    if not features.is_cuda:
        return None
    if dtype == torch.float64:
        return "ieee", 0
    required_feature = _REQUIRED_FEATURE.get(dtype)
    if required_feature is None:
        return None
    if not is_external_fake(features) and required_feature not in cuda_device_caps(features.device).features:
        return None
    state = captured_native_matmul_precision_state(triton_matmul_domain(dtype))
    return triton_dot_precision(dtype, None, state), state


def _problem(features: Tensor, basis: Tensor, weights: Tensor) -> WeightedTensorProductProblem:
    return WeightedTensorProductProblem(
        edges=features.shape[0],
        channels_in=features.shape[1],
        dim_in=features.shape[2],
        num_basis=basis.shape[2],
        dim_out=basis.shape[3],
        channels_out=weights.shape[1],
        out_segments=features.shape[0],
        dtype=features.dtype,
    )


def _require_dense_precision(dtype: torch.dtype, precision: str, state: int) -> None:
    if dtype == torch.float64:
        return
    require_native_matmul_precision_state("weighted_tensor_product", state)
    require_triton_dot_precision("weighted_tensor_product", dtype, None, precision)


def _triton_dense_forward(features: Tensor, basis: Tensor, weights: Tensor, precision: str, state: int) -> Tensor:
    with cuda_device_context(features.device):
        _require_dense_precision(features.dtype, precision, state)
        problem = _problem(features, basis, weights)
        schedule = resolve_weighted_schedule(cuda_device_caps(features.device))
        config = schedule.select_config(problem)
        out = features.new_empty((problem.edges, problem.channels_out, problem.dim_out))
        if not out.numel() or problem.channels_in * problem.num_basis * problem.dim_in == 0:
            return out.zero_()
        programs = (
            problem.edges
            * _ceil_div(problem.channels_out, config.block_output)
            * _ceil_div(problem.dim_out, config.block_dim)
        )
        _tensor_product_forward[(min(programs, CUDA_MAX_GRID_X),)](
            features,
            basis,
            weights,
            features,
            out,
            features,
            out,
            problem.edges,
            problem.edges,
            problem.edges,
            1,
            1,
            *features.stride(),
            *basis.stride(),
            *weights.stride(),
            problem.channels_in,
            problem.dim_in,
            problem.num_basis,
            problem.channels_out,
            problem.dim_out,
            DOUBLE=(features.dtype == torch.float64),
            NEGATE_FEATURES=features.is_neg(),
            NEGATE_BASIS=basis.is_neg(),
            NEGATE_WEIGHTS=weights.is_neg(),
            SEGMENTED=False,
            INPUT_PRECISION=precision,
            BLOCK_OUT=config.block_output,
            BLOCK_K=config.block_k,
            BLOCK_DIM=config.block_dim,
            FRAGMENT_EDGES=config.fragment_edges,
            num_warps=config.forward_num_warps,
        )
        return out


def _triton_dense_backward(
    grad: Tensor,
    features: Tensor,
    basis: Tensor,
    weights: Tensor,
    precision: str,
    state: int,
    need_features: bool,
    need_basis: bool,
    need_weights: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    with cuda_device_context(features.device):
        _require_dense_precision(features.dtype, precision, state)
        problem = WeightedTensorProductProblem(
            edges=features.shape[0],
            channels_in=features.shape[1],
            dim_in=features.shape[2],
            num_basis=basis.shape[2],
            dim_out=basis.shape[3],
            channels_out=grad.shape[1],
            out_segments=grad.shape[0],
            dtype=features.dtype,
        )
        config = resolve_weighted_schedule(cuda_device_caps(features.device)).select_config(problem)
        return _contraction_backward(
            grad,
            features,
            basis,
            weights,
            None,
            precision,
            (need_features, need_basis, need_weights),
            segmented=False,
            block_output=config.block_output,
            block_reduction=config.block_k,
            block_degree=config.block_dim,
            num_warps=config.backward_num_warps,
        )
