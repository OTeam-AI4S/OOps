# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
from torch import Tensor

from oops.core.math import ceil_div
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

from .contraction import _contraction_backward, _direction_args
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


def _triton_dense_forward(
    features: Tensor,
    basis: Tensor,
    weights: Tensor,
    precision: str,
    state: int,
    *,
    tangents: tuple[Tensor | None, ...] | None = None,
) -> Tensor:
    with cuda_device_context(features.device):
        _require_dense_precision(features.dtype, precision, state)
        problem = _problem(features, basis, weights)
        schedule = resolve_weighted_schedule(cuda_device_caps(features.device))
        config = schedule.select_config(problem)
        out = features.new_empty((problem.edges, problem.channels_out, problem.dim_out))
        if not out.numel() or problem.channels_in * problem.num_basis * problem.dim_in == 0:
            return out.zero_()
        if weights.shape[0] != problem.edges:
            weights = weights.expand(problem.edges, -1, -1)
            if tangents is not None and tangents[2] is not None:
                tangents = tangents[0], tangents[1], tangents[2].expand_as(weights)
        directions, signs = _direction_args(tangents)
        programs = (
            problem.edges
            * ceil_div(problem.channels_out, config.block_output)
            * ceil_div(problem.dim_out, config.block_dim)
        )
        _tensor_product_forward[(min(programs, CUDA_MAX_GRID_X),)](
            features,
            basis,
            weights,
            features,
            out,
            features,
            out,
            directions,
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
            DIRECTION_SIGNS=signs,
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
    *,
    tangents: tuple[Tensor | None, ...] | None = None,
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
        target = cuda_device_caps(features.device)
        config = resolve_weighted_schedule(target).select_config(problem)
        block_output = config.backward_block_output or config.block_output
        shared_programs = 0
        if weights.shape[0] != features.shape[0]:
            weights = weights.expand(features.shape[0], -1, -1)
            if tangents is not None and tangents[2] is not None:
                tangents = tangents[0], tangents[1], tangents[2].expand_as(weights)
            if need_weights:
                shared_programs = (target.resources.multiprocessor_count or 1) * config.shared_weight_waves
                if config.shared_weight_block_output is not None:
                    # Wider tiles reuse the edge projection. Scale the program count
                    # inversely to keep the partial weight gradients within budget.
                    shared_programs = ceil_div(shared_programs * block_output, config.shared_weight_block_output)
                    block_output = config.shared_weight_block_output
        return _contraction_backward(
            grad,
            features,
            basis,
            weights,
            None,
            precision,
            (need_features, need_basis, need_weights),
            segmented=False,
            block_output=block_output,
            block_reduction=config.backward_block_k or config.block_k,
            block_degree=config.block_dim,
            num_warps=config.backward_num_warps,
            num_stages=config.backward_num_stages,
            tangents=tangents,
            shared_weight_programs=shared_programs,
        )
