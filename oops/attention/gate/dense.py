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
    STANDARD_FLOAT_DTYPES,
    require_same_device,
    require_shape,
    require_shape_match,
)

from .native import (
    native_dense_gate_attention_output,
    native_dense_projection_jvp,
)
from .triton import (
    _run_gate_output_jvp,
    can_use_triton_gate,
    triton_gate_attention_output,
    try_resolve_gate_cuda_dtype,
)


def check_gate_output(
    attention: Tensor,
    single: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    gate_bias: Tensor | None = None,
    output_bias: Tensor | None = None,
) -> None:
    if attention.dim() < 3:
        raise ValueError("attention must have layout (..., num_heads, query_length, head_size)")
    if single.dim() != attention.dim() - 1:
        raise ValueError("single must have layout (..., query_length, single_channels)")
    *prefix, num_heads, query_length, head_size = attention.shape
    expected_single_prefix = (*prefix, query_length)
    for size, extent in zip(single.shape[:-1], expected_single_prefix, strict=True):
        require_shape(size == extent, "single must share the attention leading axes and its query_length")
    _check_gate_projection_weights(
        gate_weight, output_weight, gate_bias, output_bias, num_heads, head_size, single.shape[-1]
    )


def _check_gate_projection_weights(
    gate_weight: Tensor,
    output_weight: Tensor,
    gate_bias: Tensor | None,
    output_bias: Tensor | None,
    heads: int,
    head_size: int,
    single_channels: int,
) -> None:
    if gate_weight.dim() != 2 or output_weight.dim() != 2:
        raise ValueError("gate_weight and output_weight must be rank-2 matrices")
    message = "gate_weight must have shape (num_heads * head_size, single_channels)"
    gate_channels = output_weight.shape[1]
    require_shape(gate_weight.shape[0] == gate_channels, message)
    require_shape(gate_weight.shape[1] == single_channels, message)
    message = "output_weight input channels must equal num_heads * head_size"
    attention_channels = heads * head_size
    # Preserve the product constraint without substituting it for a size symbol.
    require_shape(gate_channels <= attention_channels, message)
    require_shape(gate_channels >= attention_channels, message)
    if gate_bias is not None:
        require_shape_match(gate_bias.shape, (gate_channels,), "gate_bias must have shape (num_heads * head_size,)")
    if output_bias is not None:
        require_shape_match(output_bias.shape, (output_weight.shape[0],), "output_bias must match the output channels")


def dense_projection_jvp(
    attention,
    single,
    gate_weight,
    output_weight,
    gate_bias,
    output_bias,
    d_attention,
    d_single,
    d_gate,
    d_output,
    d_gate_bias,
    d_output_bias,
):
    operands = (attention, single, gate_weight, output_weight, gate_bias, output_bias)
    tangents = (d_attention, d_single, d_gate, d_output, d_gate_bias, d_output_bias)
    proj_dtype = try_resolve_gate_cuda_dtype(*operands) if can_use_triton_gate(*operands, *tangents) else None
    autocast = torch.is_autocast_enabled("cuda") if proj_dtype is not None else False
    if proj_dtype is not None and all(
        tangent is None
        or (
            tangent.layout is torch.strided
            and tangent.dtype in STANDARD_FLOAT_DTYPES
            and (tangent.dtype is proj_dtype or autocast)
        )
        for tangent in tangents
    ):
        return _run_gate_output_jvp(*operands, *tangents)
    return native_dense_projection_jvp(*operands, *tangents)


def _gate_attention_output_dense(
    attention: Tensor,
    single: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    gate_bias: Tensor | None,
    output_bias: Tensor | None,
) -> Tensor:
    parameters = gate_weight, output_weight, gate_bias, output_bias
    operands = (attention, single, *parameters)
    check_gate_output(*operands)
    require_same_device("gate_attention_output", *operands)
    proj_dtype = try_resolve_gate_cuda_dtype(*operands) if can_use_triton_gate(*operands) else None
    if proj_dtype is not None:
        return triton_gate_attention_output(*operands, proj_dtype=proj_dtype)
    return native_dense_gate_attention_output(*operands)
