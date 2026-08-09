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
    HALF_DTYPES,
    STANDARD_FLOAT_DTYPES,
    independent_grad_views,
    is_compiling,
    native_autograd,
    plain_tensor_call,
    zeros_with_dependency,
)

from .activation import _stored_sigmoid
from .forward_ad import _gate_forward_mode_active, _resolve_gate_negative


def native_projection_bias_gradient(grad: Tensor, *, output_dtype: torch.dtype | None = None) -> Tensor:
    dtype = output_dtype or (torch.float32 if grad.dtype in HALF_DTYPES else grad.dtype)
    return grad.sum(tuple(range(grad.ndim - 1)), dtype=dtype)


def use_native_empty_gate_projection(*inputs: Tensor | None) -> bool:
    operands = tuple(x for x in inputs if x is not None)
    dtypes = (*STANDARD_FLOAT_DTYPES, torch.float64, torch.complex64, torch.complex128)
    return (
        (is_compiling() or plain_tensor_call(*operands))
        and all(value.layout is torch.strided and value.dtype in dtypes for value in operands)
        and not _gate_forward_mode_active(*operands)
    )


def native_empty_gate_projection(
    attention: Tensor,
    single: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    gate_bias: Tensor | None,
    output_bias: Tensor | None,
    shape: tuple[int, ...],
) -> Tensor:
    channels = gate_weight.shape[1]
    rows = zeros_with_dependency(single, (0, channels))
    gate = zeros_with_dependency(gate_weight, (0, channels))
    features = zeros_with_dependency(attention, (0, 0))
    weights = zeros_with_dependency(output_weight, (0, 0))
    gate_bias = None if gate_bias is None else zeros_with_dependency(gate_bias, (0,))
    output_bias = None if output_bias is None else zeros_with_dependency(output_bias, (0,))
    output = F.linear(_stored_sigmoid(F.linear(rows, gate, gate_bias)) * features, weights, output_bias)
    return output.reshape(shape)


def native_gate_attention_values(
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
        logits = F.linear(single[:0].reshape(0, single.shape[-1]), gate_weight, gate_bias)
        product = _stored_sigmoid(logits) * attention.reshape(0, 0)
        row = F.linear(product.reshape(1, 0), output_weight, output_bias).squeeze(0)
        expanded = row.expand(*single.shape[:-1], output_weight.shape[0])
        return expanded.contiguous() if single.is_cuda else expanded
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
        product = _native_gate_attention_product(
            attention.flatten(0, -5), single.flatten(0, -4), gate_weight, gate_bias, flat_features=flat_features
        )
        return _native_linear(product, output_weight, output_bias).reshape(*single.shape[:-1], output_weight.shape[0])
    product = _native_gate_attention_product(attention, single, gate_weight, gate_bias, flat_features=flat_features)
    return _native_linear(product, output_weight, output_bias)


def native_dense_gate_attention_output(
    attention: Tensor,
    single: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    gate_bias: Tensor | None,
    output_bias: Tensor | None,
) -> Tensor:
    parameters = gate_weight, output_weight, gate_bias, output_bias
    output_shape = (*single.shape[:-1], output_weight.shape[0])
    if statically_known_true(prod(output_shape) == 0) and use_native_empty_gate_projection(
        attention, single, *parameters
    ):
        return native_empty_gate_projection(attention, single, *parameters, output_shape)
    if attention.dim() == 3:
        return native_gate_attention_values(
            attention.transpose(-3, -2).unsqueeze(0), single.unsqueeze(0), *parameters
        ).squeeze(0)
    return native_gate_attention_values(attention.transpose(-3, -2), single, *parameters)


def native_gate_attention_output_vjp(
    upstream: Tensor,
    attention: Tensor,
    single: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    gate_bias: Tensor | None,
    output_bias: Tensor | None,
    needs: tuple[bool, ...],
    *,
    proj_dtype: torch.dtype,
    autocast: bool,
) -> tuple[Tensor | None, ...]:
    if not any(needs):
        return (None,) * 6
    operands = (attention, single, gate_weight, output_weight, gate_bias, output_bias)
    with native_autograd():
        views = independent_grad_views(operands, needs)
        active = tuple(value for value, need in zip(views, needs, strict=True) if need and value is not None)
        v_att, v_single, v_gw, v_ow, v_gb, v_ob = views
        assert v_att is not None and v_single is not None and v_gw is not None and v_ow is not None
        with torch.autocast(attention.device.type, dtype=proj_dtype, enabled=autocast):
            output = native_dense_gate_attention_output(v_att, v_single, v_gw, v_ow, v_gb, v_ob)
        gradients = iter(torch.autograd.grad(output, active, upstream, create_graph=True, materialize_grads=True))
    return tuple(next(gradients) if need else None for need in needs)


def native_dense_projection_jvp(
    attention: Tensor,
    single: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    gate_bias: Tensor | None,
    output_bias: Tensor | None,
    d_attention: Tensor | None,
    d_single: Tensor | None,
    d_gate: Tensor | None,
    d_output: Tensor | None,
    d_gate_bias: Tensor | None,
    d_output_bias: Tensor | None,
) -> tuple[Tensor, Tensor]:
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


def native_align_packed_rows(
    rows: Tensor, sizes: Tensor, source_order: tuple[int, ...], target_order: tuple[int, ...]
) -> Tensor:
    counts = sizes.prod(dim=1)
    ends = counts.cumsum(dim=0)
    offsets = torch.cat((ends.new_zeros((1,)), ends))
    positions = torch.arange(rows.shape[0], device=rows.device, dtype=torch.int64)
    owners = torch.repeat_interleave(torch.arange(sizes.shape[0], device=rows.device, dtype=torch.int64), counts)
    local = positions - offsets[owners]
    extents = sizes.index_select(0, owners)
    coordinates = [local] * len(target_order)
    for axis in reversed(target_order):
        coordinates[axis] = local % extents[:, axis]
        local = local // extents[:, axis]
    source = torch.zeros_like(positions)
    for axis in source_order:
        source = source * extents[:, axis] + coordinates[axis]
    return rows.index_select(0, offsets[owners] + source)


def _native_gate_attention_product(
    attention: Tensor,
    single: Tensor,
    gate_weight: Tensor,
    gate_bias: Tensor | None = None,
    *,
    flat_features: bool = False,
) -> Tensor:
    logits = _native_linear(single, gate_weight, gate_bias)
    gate = _stored_sigmoid(logits)
    if flat_features:
        return gate * attention.squeeze(-2)
    if not (is_compiling() and has_free_unbacked_symbols(attention)) and attention.is_contiguous():
        if is_compiling() and gate.is_contiguous():
            return gate * torch.as_strided(attention, gate.shape, gate.stride())
        return gate * attention.flatten(-2)
    return (gate.unflatten(-1, attention.shape[-2:]) * attention).flatten(-2)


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
        return dvalues, dweight, native_projection_bias_gradient(gradient) if need_bias else None, None

    @staticmethod
    def jvp(ctx, dvalues, dweight, dbias, _transpose_rows):
        values, weight = ctx.saved_tensors
        return _GateNativeLinear.apply(dvalues, weight, None, ctx.transpose_rows) + _GateNativeLinear.apply(
            values, dweight, dbias, ctx.transpose_rows
        )


def _native_linear(values: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    if is_compiling() and (has_free_unbacked_symbols(values) or has_free_unbacked_symbols(weight)):
        device = values.device.type
        if torch.is_autocast_enabled(device):
            dtype = torch.get_autocast_dtype(device)
            values = values.to(dtype) if values.dtype in STANDARD_FLOAT_DTYPES else values
            weight = weight.to(dtype) if weight.dtype in STANDARD_FLOAT_DTYPES else weight
            if bias is not None and bias.dtype in STANDARD_FLOAT_DTYPES:
                bias = bias.to(dtype)
        return _GateNativeLinear.apply(values, weight, bias, False)
    return F.linear(values, weight, bias)
