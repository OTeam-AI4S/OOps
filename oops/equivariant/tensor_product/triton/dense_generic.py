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
from functools import lru_cache

import torch
from torch import Tensor

from oops.core import select_target_profile
from oops.core._math import _next_power_of_two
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
from .profiles.sm80 import DENSE_NUM_WARPS_TARGETS
from .profiles.sm89 import DENSE_BLOCK_IN_DIM_TARGETS


@dataclass(frozen=True, slots=True)
class DenseTensorProductConfig:
    block_channels: int = 16
    block_in_dim: int = 4
    block_output: int = 32
    block_k: int = 64
    block_dim: int = 16
    num_warps: int = 4


_CONFIG = DenseTensorProductConfig()


@dataclass(frozen=True, slots=True)
class DenseTensorProductProblem:
    edges: int
    channels_in: int
    dim_in: int
    num_basis: int
    channels_out: int
    dim_out: int


_REQUIRED_FEATURE = {
    torch.float16: "tensor_core",
    torch.bfloat16: "bf16_tensor_core",
    torch.float32: "tf32_tensor_core",
}


def _dense_precision(features: Tensor, *, prepared_dtype: torch.dtype | None = None) -> tuple[str, int] | None:
    dtype = features.dtype if prepared_dtype is None else prepared_dtype
    required_feature = _REQUIRED_FEATURE.get(dtype)
    if not features.is_cuda or required_feature is None:
        return None
    if not is_external_fake(features) and required_feature not in cuda_device_caps(features.device).features:
        return None
    state = captured_native_matmul_precision_state(triton_matmul_domain(dtype))
    return triton_dot_precision(dtype, None, state), state


@lru_cache(maxsize=32)
def _config(device: torch.device) -> DenseTensorProductConfig:
    target = cuda_device_caps(device)
    num_warps = select_target_profile(_CONFIG.num_warps, target=target, profiles=DENSE_NUM_WARPS_TARGETS)
    block_in_dim = select_target_profile(_CONFIG.block_in_dim, target=target, profiles=DENSE_BLOCK_IN_DIM_TARGETS)
    return replace(_CONFIG, block_in_dim=block_in_dim, num_warps=num_warps)


def _problem(features, basis, weights):
    return DenseTensorProductProblem(
        features.shape[0], features.shape[1], features.shape[2], basis.shape[2], weights.shape[1], basis.shape[3]
    )


def _require_dense_precision(dtype: torch.dtype, precision: str, state: int) -> None:
    require_native_matmul_precision_state("weighted_tensor_product", state)
    require_triton_dot_precision("weighted_tensor_product", dtype, None, precision)


def _triton_dense_forward(features, basis, weights, precision, state):
    with cuda_device_context(features.device):
        _require_dense_precision(features.dtype, precision, state)
        c, p = _config(features.device), _problem(features, basis, weights)
        c = replace(c, block_k=min(c.block_k, max(16, _next_power_of_two(max(1, p.channels_in * p.num_basis)))))
        out = features.new_empty((p.edges, p.channels_out, p.dim_out))
        if not out.numel() or p.channels_in * p.num_basis * p.dim_in == 0:
            return out.zero_()
        features, basis, weights = (value.resolve_neg() for value in (features, basis, weights))
        programs = (
            p.edges
            * ((p.channels_out + c.block_output - 1) // c.block_output)
            * ((p.dim_out + c.block_dim - 1) // c.block_dim)
        )
        _tensor_product_forward[(min(programs, CUDA_MAX_GRID_X),)](
            features,
            basis,
            weights,
            features,
            out,
            p.edges,
            p.edges,
            *features.stride(),
            *basis.stride(),
            *weights.stride(),
            p.channels_in,
            p.dim_in,
            p.num_basis,
            p.channels_out,
            p.dim_out,
            c.block_output,
            c.block_k,
            c.block_dim,
            precision,
            1,
            out,
            p.edges,
            0,
            1,
            False,
            num_warps=c.num_warps,
        )
        return out


def _triton_dense_backward(grad, features, basis, weights, precision, state, need_features, need_basis, need_weights):
    with cuda_device_context(features.device):
        _require_dense_precision(features.dtype, precision, state)
        c = _config(features.device)
        c = replace(c, block_k=min(c.block_k, max(16, _next_power_of_two(max(1, features.shape[1] * basis.shape[2])))))
        block_input = min(c.block_in_dim, _next_power_of_two(max(_CONFIG.block_in_dim, features.shape[2])))
        return _contraction_backward(
            grad,
            features,
            basis,
            weights,
            None,
            precision,
            (need_features, need_basis, need_weights),
            segmented=False,
            block_channels=c.block_channels,
            block_input=block_input,
            block_output=c.block_output,
            block_reduction=c.block_k,
            block_degree=c.block_dim,
            feature_num_warps=c.num_warps,
            weight_num_warps=c.num_warps,
        )
