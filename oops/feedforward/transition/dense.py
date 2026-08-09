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
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    HALF_DTYPES,
    STANDARD_FLOAT_DTYPES,
    cuda_autocast_target_dtype,
    is_compiling,
    require_cuda,
    require_no_forward_mode,
    require_same_device,
    require_shape_match,
    require_strided,
    unsupported,
)

from .triton import (
    prepare_transition_operands,
    resolve_transition_precisions,
    triton_transition,
)


def _transition_dense(input: Tensor, weights: tuple[Tensor, ...], input_norm_eps: float) -> Tensor:
    input_norm_weight, input_norm_bias, gate_weight, up_weight, down_weight = weights
    require_no_forward_mode("transition", input, *weights)
    _check_shapes(input, weights)
    require_cuda("transition", input, *weights)
    require_same_device("transition", input, *weights)
    require_strided("transition", input, *weights)

    autocast_dtype = cuda_autocast_target_dtype(input)
    dtype = autocast_dtype or input.dtype
    affine_dtype = input_norm_weight.dtype
    if not (
        input.dtype in STANDARD_FLOAT_DTYPES
        and affine_dtype == input_norm_bias.dtype
        and (affine_dtype == dtype or (dtype in HALF_DTYPES and affine_dtype in (input.dtype, torch.float32)))
        and (
            all(weight.dtype in STANDARD_FLOAT_DTYPES for weight in weights[2:])
            if autocast_dtype is not None
            else gate_weight.dtype == up_weight.dtype == down_weight.dtype == dtype
        )
    ):
        raise unsupported(
            "transition",
            "requires float16, bfloat16, or float32 activations and matching weights, with optional "
            "float32 normalization parameters for half activations",
            input_dtype=input.dtype,
            weight_dtypes=tuple(weight.dtype for weight in weights),
        )

    deferred_dtype = None
    if autocast_dtype is not None and any(value.dtype != dtype for value in (input, *weights[2:])):
        if statically_known_true((input.numel() > 0) & (weights[2].shape[0] > 0)):
            input, weights = prepare_transition_operands(input, weights, dtype)
        else:
            deferred_dtype = dtype
    native_matmul_state = resolve_transition_precisions(dtype)
    return triton_transition(
        input,
        weights,
        input_norm_eps,
        native_matmul_state,
        is_compiling(),
        deferred_dtype,
    )


def _check_shapes(input: Tensor, weights: tuple[Tensor, ...]) -> None:
    if input.dim() < 1:
        raise ValueError(f"transition input requires a final feature dimension; got shape {tuple(input.shape)}")

    gate_weight = weights[2]
    if gate_weight.dim() != 2:
        raise ValueError(f"gate_weight must have rank 2; got shape {tuple(gate_weight.shape)}")

    input_channels = input.shape[-1]
    gate_width = gate_weight.shape[0]
    expected = (
        (input_channels,),
        (input_channels,),
        (gate_width, input_channels),
        (gate_width, input_channels),
        (input_channels, gate_width),
    )
    names = ("input_norm_weight", "input_norm_bias", "gate_weight", "up_weight", "down_weight")
    for name, weight, want in zip(names, weights, expected, strict=True):
        require_shape_match(weight.shape, want, f"{name} must have shape matching the input and hidden widths")
