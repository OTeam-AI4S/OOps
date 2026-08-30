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
from danling.tensors import NestedTensor
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    STANDARD_FLOAT_DTYPES,
    copy_cuda_operand,
    cuda_autocast_target_dtype,
    empty_with_dependencies,
    is_tracing,
    prepare_cuda_autocast_operands,
    require_no_forward_mode,
    require_same_device,
    require_shape,
    require_shape_match,
    unsupported,
)

from .layout import _align_continuous_values
from .precision import _resolve_categorical_msa_projection_native_matmul_state
from .triton import (
    prepare_eager_categorical_msa_projection,
    supports_prepared_categorical_msa_projection,
    triton_categorical_msa_projection,
)


def _categorical_msa_projection_dense(
    tokens: Tensor,
    continuous: Tensor,
    weight: Tensor,
    *,
    alignment: tuple[NestedTensor, NestedTensor] | None = None,
) -> Tensor:
    if alignment is None:
        require_shape_match(continuous.shape, (*tokens.shape, 2), "continuous must have shape (*tokens.shape, 2)")
    if weight.dim() != 2:
        raise ValueError("weight must have shape (C, V + 2)")
    require_shape(weight.shape[1] >= 2, "weight must have two continuous feature columns")
    require_shape((weight.shape[1] > 2) | (tokens.numel() == 0), "nonempty tokens require a positive vocabulary size")
    require_no_forward_mode("categorical_msa_projection", continuous, weight)
    require_same_device("categorical_msa_projection", tokens, continuous, weight)

    if tokens.dtype not in (torch.int32, torch.int64):
        raise unsupported(
            "categorical_msa_projection",
            "requires int32 or int64 token indices",
            token_dtype=tokens.dtype,
        )
    amp_dtype = cuda_autocast_target_dtype(continuous)
    continuous_dtype, weight_dtype = (
        amp_dtype if amp_dtype is not None and value.dtype in STANDARD_FLOAT_DTYPES else value.dtype
        for value in (continuous, weight)
    )
    if continuous_dtype not in STANDARD_FLOAT_DTYPES or weight_dtype is not continuous_dtype:
        raise unsupported(
            "categorical_msa_projection",
            "requires float16/bfloat16/float32 continuous features and weights in one prepared dtype",
            continuous_dtype=continuous_dtype,
            weight_dtype=weight_dtype,
        )

    output_shape = (*tokens.shape, weight.shape[0])
    empty = (tokens.numel() == 0) | (weight.shape[0] == 0)
    if statically_known_true(empty) or (not tokens.is_cuda and empty is not False):
        require_shape(empty, "categorical_msa_projection requires CUDA operands for nonempty outputs")
        output = torch.empty(output_shape, device=continuous.device, dtype=continuous_dtype)
        return empty_with_dependencies(output, continuous, weight).to(continuous_dtype)

    if alignment is not None:
        continuous = _align_continuous_values(*alignment, weight.shape[0])

    tracing = is_tracing(tokens)
    prepared_dtype = None
    if (
        tracing
        and not statically_known_true((tokens.numel() > 0) & (weight.shape[0] > 0))
        and (continuous_dtype != continuous.dtype or weight_dtype != weight.dtype)
    ):
        prepared_dtype = continuous_dtype
    if prepared_dtype is None:
        if tracing:
            if continuous_dtype != continuous.dtype:
                continuous = copy_cuda_operand(continuous, continuous_dtype)
            if weight_dtype != weight.dtype:
                weight = copy_cuda_operand(weight, weight_dtype)
        else:
            continuous, weight = prepare_cuda_autocast_operands(continuous, (continuous, weight))
    plan = None
    if tracing:
        supported = supports_prepared_categorical_msa_projection(tokens, continuous, weight)
    else:
        plan = prepare_eager_categorical_msa_projection(tokens, continuous, weight)
        supported = plan is not None
    if not supported:
        raise unsupported(
            "categorical_msa_projection",
            "requires strided CUDA operands",
            token_shape=tuple(tokens.shape),
            continuous_shape=tuple(continuous.shape),
            weight_shape=tuple(weight.shape),
            device=tokens.device,
        )
    native_matmul_state = _resolve_categorical_msa_projection_native_matmul_state(continuous_dtype)
    return triton_categorical_msa_projection(
        tokens, continuous, weight, native_matmul_state, plan, prepared_dtype=prepared_dtype
    )
