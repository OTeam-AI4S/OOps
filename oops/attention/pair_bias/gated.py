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

from functools import partial

import torch
from danling.tensors import NestedTensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.attention.flash import check_head_major_qkv
from oops.runtime import (
    forward_mode_active,
    functorch_transforms_active,
    is_tracing,
    matmul_precision,
    plain_tensor_call,
    require_strided,
    unsupported,
)

from ..gate.dense import check_gate_output
from ..gate.triton import try_resolve_gate_cuda_dtype
from . import triton as _pair_bias_triton
from .execution import _execute_pair_bias_attention
from .gated_wave import _gated_waves_forward, _gated_waves_inference, _GatedWaves, _run_gated_waves
from .prefix_layout import _prepare_prefixed_dense_attention
from .primal import _gated_output, _primal_attention
from .triton.ops import _prepare_eager_pair_bias_attention, _supports_pair_bias_contract

_OPERATOR = "gated_pair_bias_attention"


def _execute_gated_pair_bias_attention(
    single, query, key, value, mask, bias, gate_weight, output_weight, gate_bias, output_bias, scale, *, jvp_level=None
):
    operands = (single, query, key, value, mask, bias, gate_weight, output_weight, gate_bias)
    has_nested = any(isinstance(tensor, NestedTensor) for tensor in (single, query, key, value, mask, bias))
    skip_values = (
        has_nested
        and output_weight.ndim == 2
        and (scale is None or type(scale) in (float, int))
        and statically_known_true(output_weight.shape[0] == 0)
    )
    if jvp_level is not None:
        return _gated_output(
            operands, scale, output_bias, attention=partial(_primal_attention, level=jvp_level, skip_values=skip_values)
        )
    if has_nested:
        if skip_values:
            return _gated_output(
                operands, scale, output_bias, attention=partial(_execute_pair_bias_attention, skip_values=True)
            )
        return _gated_output(operands, scale, output_bias)
    tensors = (single, query, key, value, bias, gate_weight, output_weight, gate_bias, output_bias)
    if (
        forward_mode_active(*tensors)
        or functorch_transforms_active()
        or (not is_tracing(*tensors, mask) and not plain_tensor_call(*tensors, mask))
    ):
        return _gated_output(operands, scale, output_bias)
    return _dense_gated_pair_bias_attention(operands, output_bias, scale)


def _dense_gated_pair_bias_attention(operands, output_bias, scale):
    single, query, key, value, mask, bias, gate_weight, output_weight, gate_bias = operands
    tensors = (single, query, key, value, bias, gate_weight, output_weight, gate_bias, output_bias)
    check_head_major_qkv(query, key, value)
    check_gate_output(query, single, gate_weight, output_weight, gate_bias, output_bias)
    if not query.is_cuda:
        raise unsupported(_OPERATOR, "requires CUDA tensors", device=query.device)
    require_strided(_OPERATOR, query, key, value, mask, bias)
    autocast = torch.is_autocast_enabled("cuda")
    amp_dtype = torch.get_autocast_dtype("cuda") if autocast else None
    proj_dtype = try_resolve_gate_cuda_dtype(
        query, single, gate_weight, output_weight, gate_bias, output_bias, amp_dtype=amp_dtype
    )
    if proj_dtype is None or statically_known_true(gate_weight.shape[0] == 0):
        return _gated_output(operands, scale, output_bias)

    rank = query.dim()
    output_shape = None
    if rank > 5:
        query, key, value, mask, bias = _prepare_prefixed_dense_attention(query, key, value, mask, bias)
        output_shape = (*single.shape[:-1], output_weight.shape[0])
        single = single.flatten(0, -4)
        operands = (single, query, key, value, mask, bias, gate_weight, output_weight, gate_bias)
    elif mask is not None and mask.dim() > rank:
        raise unsupported(_OPERATOR, "mask rank must not exceed query rank")

    compiling = is_tracing(query)
    if compiling:
        supported = _pair_bias_triton.supports_pair_bias_attention(query, key, value, mask, bias)
    elif query.numel() == 0 or key.numel() == 0:
        supported = _supports_pair_bias_contract(query, key, value, mask, bias)
    else:
        supported = _prepare_eager_pair_bias_attention(query, key, value, mask, bias) is not None
    if not supported:
        raise unsupported(
            _OPERATOR,
            "requires CUDA float16/bfloat16/float32 query/key/value sharing one dtype with "
            "a launchable head size, a pair bias in that dtype or float32 at the query's own rank, "
            "and a compatible bool keep mask within CUDA grid limits",
            device=query.device,
            query_dtype=query.dtype,
            query_shape=tuple(query.shape),
            key_shape=tuple(key.shape),
            pair_bias_dtype=bias.dtype,
            pair_bias_shape=tuple(bias.shape),
        )

    if rank == 3:
        operands = (
            single.unsqueeze(0),
            query.unsqueeze(0),
            key.unsqueeze(0),
            value.unsqueeze(0),
            None if mask is None else mask.unsqueeze(0),
            bias.unsqueeze(0),
            gate_weight,
            output_weight,
            gate_bias,
        )

    att_precision = matmul_precision(query.dtype)
    proj_precision = matmul_precision(proj_dtype)
    training = torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in tensors)
    needs = [tensor is not None and tensor.requires_grad for tensor in operands] if training else [False] * 9
    if compiling:
        if training:
            output = _gated_waves_forward(
                *operands, output_bias, scale, proj_dtype, att_precision, proj_precision, autocast, needs
            )[0]
        else:
            output = _gated_waves_inference(*operands, output_bias, scale, proj_dtype, att_precision, proj_precision)
    elif training:
        output = _GatedWaves.apply(
            *operands, output_bias, scale, proj_dtype, att_precision, proj_precision, autocast, needs
        )
    else:
        output = _run_gated_waves(operands, output_bias, scale, proj_dtype, att_precision, proj_precision, needs)[0]
    if output_shape is not None:
        return output.reshape(output_shape)
    return output.squeeze(0) if rank == 3 else output
