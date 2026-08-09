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

from oops.runtime import (
    captured_native_matmul_precision_state,
    empty_contiguous,
    require_native_matmul_precision_state,
    triton_dot_precision,
    triton_matmul_domain,
)

from ..layout import _prepare_adaptive_layer_norm_operands
from .generic import triton_adaptive_layer_norm


def _resolve_adaptive_layer_norm_precisions(compute_dtype: torch.dtype) -> tuple[str, int]:
    native_matmul_state = captured_native_matmul_precision_state(triton_matmul_domain(compute_dtype))
    return (
        triton_dot_precision(compute_dtype, None, native_matmul_state),
        native_matmul_state,
    )


def _require_adaptive_layer_norm_native_matmul_state(expected: int) -> None:
    require_native_matmul_precision_state("adaptive_layer_norm", expected)


_ADAPTIVE_LAYER_NORM_SCHEMA = (
    "(Tensor input, Tensor conditioning, Tensor conditioning_projection_weight, "
    "Tensor conditioning_scale_bias, Tensor? conditioning_norm_weight, float input_norm_eps, "
    "float conditioning_norm_eps, str input_precision, int native_matmul_state, "
    "bool guard_native_matmul_state, ScalarType? deferred_dtype) -> Tensor"
)


@torch.library.custom_op(
    "oops::_adaptive_layer_norm_forward",
    mutates_args=(),
    device_types="cuda",
    schema=_ADAPTIVE_LAYER_NORM_SCHEMA,
)
def _adaptive_layer_norm_forward(
    input: Tensor,
    conditioning: Tensor,
    conditioning_projection_weight: Tensor,
    conditioning_scale_bias: Tensor,
    conditioning_norm_weight: Tensor | None,
    input_norm_eps: float,
    conditioning_norm_eps: float,
    input_precision: str,
    native_matmul_state: int,
    guard_native_matmul_state: bool,
    deferred_dtype: torch.dtype | None,
) -> Tensor:
    if guard_native_matmul_state:
        _require_adaptive_layer_norm_native_matmul_state(native_matmul_state)
    operands = (input, conditioning, conditioning_projection_weight, conditioning_scale_bias, conditioning_norm_weight)
    if deferred_dtype is not None:
        if input.numel() == 0:
            return empty_contiguous(input.shape, device=input.device, dtype=deferred_dtype)
        operands = _prepare_adaptive_layer_norm_operands(*operands, deferred_dtype)
    return triton_adaptive_layer_norm(
        *operands,
        input_norm_eps,
        conditioning_norm_eps,
        input_precision,
    )


@torch.library.register_fake(_adaptive_layer_norm_forward)
def _adaptive_layer_norm_forward_fake(
    input: Tensor,
    conditioning: Tensor,
    conditioning_projection_weight: Tensor,
    conditioning_scale_bias: Tensor,
    conditioning_norm_weight: Tensor | None,
    input_norm_eps: float,
    conditioning_norm_eps: float,
    input_precision: str,
    native_matmul_state: int,
    guard_native_matmul_state: bool,
    deferred_dtype: torch.dtype | None,
) -> Tensor:
    del conditioning, conditioning_projection_weight, conditioning_scale_bias, conditioning_norm_weight
    del input_norm_eps, conditioning_norm_eps, input_precision, native_matmul_state, guard_native_matmul_state
    return empty_contiguous(
        input.shape, device=input.device, dtype=input.dtype if deferred_dtype is None else deferred_dtype
    )


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
_NEGATIVE_DISPATCH.impl("_adaptive_layer_norm_forward", torch.library.fallthrough_kernel)
