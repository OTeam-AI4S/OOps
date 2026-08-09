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

from math import prod

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import has_free_unbacked_symbols, statically_known_true
from torch.nn import functional as F

from oops.runtime import (
    STANDARD_FLOAT_DTYPES,
    forward_mode_active,
    functorch_transforms_active,
    is_compiling,
    plain_tensor_call,
    require_same_device,
    require_shape,
    require_shape_match,
    zeros_with_dependency,
)

from .activation import _stored_sigmoid
from .forward_ad import _gate_forward_mode_active, _resolve_gate_negative
from .triton import project_gate, project_gate_with_wide_weight_gradient, projection_bias_gradient, projection_operands
from .triton.generic import _wide_projection_matmul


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


def linear_with_wide_weight_gradient(
    values: Tensor, weight: Tensor, weight_gradient_owner: Tensor | None, bias: Tensor | None = None
) -> Tensor:
    if weight_gradient_owner is None:
        return _linear(values, weight, bias)
    return _WideGateLinear.apply(values, weight, weight_gradient_owner, bias)


def gate_attention_product(
    attention: Tensor,
    single: Tensor,
    gate_weight: Tensor,
    gate_bias: Tensor | None = None,
    *,
    weight_gradient_owner: Tensor | None = None,
    flat_features: bool = False,
) -> Tensor:
    if (
        attention.is_cuda
        and not functorch_transforms_active()
        and not forward_mode_active(attention, single, gate_weight, gate_bias)
    ):
        operands = projection_operands(attention, single, gate_weight, gate_bias)
        if operands is not None:
            if weight_gradient_owner is not None:
                prepared_single, _, bias, problem = operands
                return project_gate_with_wide_weight_gradient(
                    attention, prepared_single, weight_gradient_owner, bias, problem
                )
            return project_gate(attention, *operands)
    logits = linear_with_wide_weight_gradient(single, gate_weight, weight_gradient_owner, gate_bias)
    gate = _stored_sigmoid(logits)
    if flat_features:
        return gate * attention.squeeze(-2)
    if not (is_compiling() and has_free_unbacked_symbols(attention)) and attention.is_contiguous():
        if is_compiling() and gate.is_contiguous():
            # Align the contiguous views without substituting the symbolic head product.
            return gate * torch.as_strided(attention, gate.shape, gate.stride())
        return gate * attention.flatten(-2)
    return (gate.unflatten(-1, attention.shape[-2:]) * attention).flatten(-2)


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
    # This is the product rule at the stored native projection boundaries.
    features = attention.transpose(-3, -2).flatten(-2)
    gate = _stored_sigmoid(F.linear(single, gate_weight, gate_bias))
    product = gate * features
    result = F.linear(product, output_weight, output_bias)
    d_logits = None if d_single is None else F.linear(d_single, gate_weight)
    if d_gate is not None:
        term = F.linear(single, d_gate)
        d_logits = term if d_logits is None else d_logits + term
    if d_gate_bias is not None:
        term = d_gate_bias.to(gate.dtype)
        d_logits = term.expand_as(gate) if d_logits is None else d_logits + term
    d_product = None
    if d_logits is not None:
        d_sigmoid = (
            d_logits * gate * (1 - gate) if gate.is_complex() else torch.ops.aten.sigmoid_backward(d_logits, gate)
        )
        d_product = d_sigmoid * features
    if d_attention is not None:
        term = gate * d_attention.transpose(-3, -2).flatten(-2)
        d_product = term if d_product is None else d_product + term
    direction = None if d_product is None else F.linear(d_product, output_weight)
    if d_output is not None:
        term = F.linear(product, d_output)
        direction = term if direction is None else direction + term
    if direction is None:
        direction = torch.zeros_like(result)
    if d_output_bias is not None:
        direction = direction + d_output_bias.to(result.dtype)
    return result, direction


def _gate_attention_output_dense(
    attention: Tensor,
    single: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    gate_bias: Tensor | None,
    output_bias: Tensor | None,
) -> Tensor:
    parameters = gate_weight, output_weight, gate_bias, output_bias
    check_gate_output(attention, single, *parameters)
    require_same_device("gate_attention_output", attention, single, *parameters)
    output_shape = (*single.shape[:-1], output_weight.shape[0])
    if statically_known_true(prod(output_shape) == 0) and _use_empty_gate_projection(attention, single, *parameters):
        return _empty_gate_projection(attention, single, *parameters, output_shape)
    if attention.dim() == 3:
        return _gate_attention_values(
            attention.transpose(-3, -2).unsqueeze(0), single.unsqueeze(0), *parameters
        ).squeeze(0)
    return _gate_attention_values(attention.transpose(-3, -2), single, *parameters)


def _use_empty_gate_projection(*inputs) -> bool:
    operands = tuple(x for x in inputs if x is not None)
    dtypes = (*STANDARD_FLOAT_DTYPES, torch.float64, torch.complex64, torch.complex128)
    return (
        (is_compiling() or plain_tensor_call(*operands))
        and all(value.layout is torch.strided and value.dtype in dtypes for value in operands)
        and not _gate_forward_mode_active(*operands)
    )


def _empty_gate_projection(attention, single, gate_weight, output_weight, gate_bias, output_bias, shape):
    # The empty projections retain the native mixed VJPs without saving or reading payloads.
    channels = gate_weight.shape[1]
    rows = zeros_with_dependency(single, (0, channels))
    gate = zeros_with_dependency(gate_weight, (0, channels))
    features = zeros_with_dependency(attention, (0, 0))
    weights = zeros_with_dependency(output_weight, (0, 0))
    gate_bias = None if gate_bias is None else zeros_with_dependency(gate_bias, (0,))
    output_bias = None if output_bias is None else zeros_with_dependency(output_bias, (0,))
    output = F.linear(_stored_sigmoid(F.linear(rows, gate, gate_bias)) * features, weights, output_bias)
    return output.reshape(shape)


def _gate_attention_values(
    attention: Tensor,
    single: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    gate_bias: Tensor | None,
    output_bias: Tensor | None,
    *,
    flat_features: bool = False,
) -> Tensor:
    if statically_known_true(output_weight.shape[1] == 0):
        # A literal zero row extracts the native dtype and VJP without a symbolic empty GEMM.
        logits = F.linear(single[:0].reshape(0, single.shape[-1]), gate_weight, gate_bias)
        product = _stored_sigmoid(logits) * attention.reshape(0, 0)
        row = F.linear(product.reshape(1, 0), output_weight, output_bias).squeeze(0)
        return row.expand(*single.shape[:-1], output_weight.shape[0])
    if (
        is_compiling()
        and attention.device.type in ("cpu", "cuda")
        and not statically_known_true((attention.numel() == 0) | (output_weight.shape[0] == 0))
    ):
        attention, single, gate_weight, output_weight = (
            _resolve_gate_negative(value) for value in (attention, single, gate_weight, output_weight)
        )
        if gate_bias is not None:
            gate_bias = _resolve_gate_negative(gate_bias)
        if output_bias is not None:
            output_bias = _resolve_gate_negative(output_bias)
    if attention.dim() > 5:
        product = gate_attention_product(
            attention.flatten(0, -5), single.flatten(0, -4), gate_weight, gate_bias, flat_features=flat_features
        )
        return _linear(product, output_weight, output_bias).reshape(*single.shape[:-1], output_weight.shape[0])
    product = gate_attention_product(attention, single, gate_weight, gate_bias, flat_features=flat_features)
    return _linear(product, output_weight, output_bias)


@torch.library.custom_op("oops::_gate_native_linear", mutates_args=())
def _gate_native_linear(values: Tensor, weight: Tensor, bias: Tensor | None, transpose_rows: bool) -> Tensor:
    if transpose_rows:
        rows = prod(values.shape[:-1])
        values = values.reshape(rows, values.shape[-1]).t()
        weight = weight.reshape(rows, weight.shape[-1]).mH
    with torch.autocast(values.device.type, enabled=False):
        return F.linear(values, weight, bias)


@_gate_native_linear.register_fake
def _gate_native_linear_fake(values: Tensor, weight: Tensor, bias: Tensor | None, transpose_rows: bool) -> Tensor:
    shape = (values.shape[-1], weight.shape[-1]) if transpose_rows else (*values.shape[:-1], weight.shape[0])
    return values.new_empty(shape)


@torch.compiler.allow_in_graph
class _GateNativeLinear(torch.autograd.Function):
    @staticmethod
    def forward(values, weight, bias, transpose_rows):
        return _gate_native_linear(values, weight, bias, transpose_rows)

    @staticmethod
    def setup_context(ctx, inputs, output):
        values, weight, _, ctx.transpose_rows = inputs
        ctx.save_for_backward(values if ctx.needs_input_grad[1] else None, weight if ctx.needs_input_grad[0] else None)
        ctx.save_for_forward(values, weight)

    @staticmethod
    def backward(ctx, gradient):
        values, weight = ctx.saved_tensors
        need_values, need_weight, need_bias = ctx.needs_input_grad[:3]
        if ctx.transpose_rows:
            dvalues = _GateNativeLinear.apply(weight, gradient, None, False) if need_values else None
            dweight = _GateNativeLinear.apply(values, gradient.mH, None, False) if need_weight else None
        else:
            dvalues = _GateNativeLinear.apply(gradient, weight.mH, None, False) if need_values else None
            dweight = _GateNativeLinear.apply(gradient, values, None, True) if need_weight else None
        return dvalues, dweight, projection_bias_gradient(gradient) if need_bias else None, None

    @staticmethod
    def jvp(ctx, dvalues, dweight, dbias, _transpose_rows):
        values, weight = ctx.saved_tensors
        return _GateNativeLinear.apply(dvalues, weight, None, ctx.transpose_rows) + _GateNativeLinear.apply(
            values, dweight, dbias, ctx.transpose_rows
        )


def _linear(values: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    if is_compiling() and (has_free_unbacked_symbols(values) or has_free_unbacked_symbols(weight)):
        # Native mm backward inspects concrete transpose strides, including at empty sizes.
        device = values.device.type
        if torch.is_autocast_enabled(device):
            dtype = torch.get_autocast_dtype(device)
            values = values.to(dtype) if values.dtype in STANDARD_FLOAT_DTYPES else values
            weight = weight.to(dtype) if weight.dtype in STANDARD_FLOAT_DTYPES else weight
            if bias is not None and bias.dtype in STANDARD_FLOAT_DTYPES:
                bias = bias.to(dtype)
        return _GateNativeLinear.apply(values, weight, bias, False)
    return F.linear(values, weight, bias)


class _WideGateLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, single: Tensor, weight: Tensor, weight_gradient_owner: Tensor, bias: Tensor | None) -> Tensor:
        logits = F.linear(single, weight, bias)
        ctx.logits_dtype = logits.dtype
        ctx.save_for_backward(single, weight_gradient_owner)
        return logits

    @staticmethod
    def backward(ctx, grad: Tensor) -> tuple[Tensor | None, None, Tensor, Tensor | None]:
        single, weight_gradient_owner = ctx.saved_tensors
        with torch.autocast("cuda", enabled=False):
            grad_single = None
            if ctx.needs_input_grad[0]:
                weight = weight_gradient_owner.to(ctx.logits_dtype)
                grad_single = torch.matmul(grad, weight.conj()).to(single.dtype)
            grad_weight = _wide_projection_matmul(
                grad.flatten(0, -2).t(), single.to(ctx.logits_dtype).flatten(0, -2).conj()
            )
        return grad_single, None, grad_weight, projection_bias_gradient(grad) if ctx.needs_input_grad[3] else None
