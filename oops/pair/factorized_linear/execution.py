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

import math

import torch
from torch import Tensor

from oops.runtime import (
    autograd_function_active,
    functorch_transforms_active,
    is_tracing,
    needs_grad,
    unsupported,
)

from . import empty as _empty  # noqa: F401
from . import triton as _triton
from .precision import _resolve_factorized_linear_precisions


def _fused_forward(
    pair_features: Tensor,
    token_features: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    pair_prefix_size: int,
    *,
    prepared_dtype: torch.dtype | None = None,
) -> Tensor:
    dtype = pair_features.dtype if prepared_dtype is None else prepared_dtype
    input_precision, native_matmul_state = _resolve_factorized_linear_precisions(dtype)
    if prepared_dtype is not None:
        return _triton.triton_factorized_linear(
            pair_features,
            token_features,
            weight,
            bias,
            pair_prefix_size,
            input_precision,
            native_matmul_state,
            prepared_dtype=prepared_dtype,
        )
    tokens = pair_features.shape[-2]
    already_flat = pair_features.dim() == 4
    if already_flat:
        flat_pair, flat_token = pair_features, token_features
    else:
        batches = math.prod(pair_features.shape[:-3])
        flat_pair = pair_features.reshape(batches, tokens, tokens, pair_features.shape[-1])
        flat_token = token_features.reshape(batches, tokens, token_features.shape[-1])
    tracing = is_tracing(flat_pair)
    eager_plans = None
    if tracing:
        supported = _triton.supports_factorized_linear(
            flat_pair,
            flat_token,
            weight,
            bias,
            pair_prefix_size,
            input_precision,
        )
    else:
        eager_plans = _triton.prepare_eager_factorized_linear(
            flat_pair,
            flat_token,
            weight,
            bias,
            pair_prefix_size,
            input_precision,
        )
        supported = eager_plans is not None
    if not supported:
        raise unsupported(
            "factorized_linear",
            "requires CUDA float16/bfloat16/float32 pair features, token features, weight and "
            "bias that share one dtype and are contiguous on one device, with launchable "
            "pair and token projection plans",
            pair_dtype=pair_features.dtype,
            token_dtype=token_features.dtype,
            weight_dtype=weight.dtype,
            bias_dtype=None if bias is None else bias.dtype,
            device=pair_features.device,
            pair_shape=tuple(pair_features.shape),
            token_shape=tuple(token_features.shape),
            weight_shape=tuple(weight.shape),
        )
    # torch.func transforms and direct forward_ad duals must both reach the JVP rule.
    if tracing:
        out = _triton.triton_factorized_linear(
            flat_pair,
            flat_token,
            weight,
            bias,
            pair_prefix_size,
            input_precision,
            native_matmul_state,
        )
    else:
        transforms_active = functorch_transforms_active()
        function_active = autograd_function_active(
            flat_pair,
            flat_token,
            weight,
            bias,
            transforms_active=transforms_active,
        )
        if transforms_active and not function_active:
            out = _triton.triton_factorized_linear(
                flat_pair,
                flat_token,
                weight,
                bias,
                pair_prefix_size,
                input_precision,
                native_matmul_state,
            )
        elif function_active:
            out = _triton._FactorizedPairLinear.apply(
                flat_pair,
                flat_token,
                weight,
                bias,
                pair_prefix_size,
                input_precision,
                native_matmul_state,
            )
        elif needs_grad(flat_pair, flat_token, weight, bias):
            assert eager_plans is not None
            out = _triton._EagerFactorizedPairLinear.apply(
                flat_pair,
                flat_token,
                weight,
                bias,
                pair_prefix_size,
                input_precision,
                native_matmul_state,
                eager_plans,
            )
        else:
            assert eager_plans is not None
            out = _triton.eager_factorized_linear(
                flat_pair,
                flat_token,
                weight,
                bias,
                pair_prefix_size,
                input_precision,
                eager_plans,
            )
    if already_flat:
        return out
    return out.reshape(*pair_features.shape[:-3], tokens, tokens, weight.shape[0])
