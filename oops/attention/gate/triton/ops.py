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

from oops.runtime import is_compiling, is_external_fake, needs_grad, require_triton_dot_precision

from ..activation import _stored_sigmoid
from .generic import (
    _OPERATOR,
    _attention_gate_multiply_backward_impl,
    _can_fuse_backward_single,
    _gated_shape,
    _native_logits,
    _projection_backward_impl,
    _projection_backward_single_impl,
    _projection_forward_impl,
    _projection_inference_impl,
    _projection_linear_gradients,
    projection_bias_gradient,
)
from .schedule import GateProjectionProblem


def project_gate(
    attention: Tensor, single: Tensor, weight: Tensor, bias: Tensor | None, problem: GateProjectionProblem
) -> Tensor:
    precision = problem.input_precision
    training = needs_grad(attention, single, weight, bias)
    if is_compiling() or is_external_fake(attention):
        if training:
            return _attention_gate_projection_forward(attention, single, weight, bias, precision)[0]
        return _attention_gate_projection_inference(attention, single, weight, bias, precision)
    if training:
        return _GateProjection.apply(attention, single, weight, bias, precision, problem)
    return _projection_inference_impl(attention, single, weight, bias, precision, problem)


def project_gate_with_wide_weight_gradient(
    attention: Tensor, single: Tensor, weight: Tensor, bias: Tensor | None, problem: GateProjectionProblem
) -> Tensor:
    r"""Use the prepared projection dtype with an FP32 weight-gradient owner."""
    return _GateProjection.apply(attention, single, weight, bias, problem.input_precision, problem)


class _Relabel(torch.autograd.Function):
    r"""Forward uses ``values``; derivatives follow ``source``."""

    @staticmethod
    def forward(ctx, values: Tensor, source: Tensor) -> Tensor:
        del ctx, source
        return values.detach()

    @staticmethod
    def backward(ctx, grad: Tensor) -> tuple[None, Tensor]:
        del ctx
        return None, grad


def _multiply_backward_graph(
    grad: Tensor, attention: Tensor, logits: Tensor, need_attention: bool, need_logits: bool
) -> tuple[Tensor | None, Tensor | None]:
    grad_attention, grad_logits = _attention_gate_multiply_backward_impl(
        grad, attention, logits, need_attention, need_logits
    )
    gate = _stored_sigmoid(logits)
    if grad_attention is not None:
        composed_attention = (grad * gate).reshape(attention.shape)
        grad_attention = _Relabel.apply(grad_attention, composed_attention)
    if grad_logits is not None:
        composed_logits = torch.ops.aten.sigmoid_backward(grad * attention.reshape(logits.shape), gate)
        grad_logits = _Relabel.apply(grad_logits, composed_logits)
    return grad_attention, grad_logits


def _projection_backward_graph(
    grad: Tensor,
    attention: Tensor,
    single: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    logits: Tensor,
    need_attention: bool,
    need_single: bool,
    need_weight: bool,
    need_bias: bool,
    *,
    wide_weight: bool = False,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    if need_single or need_weight:
        logits = _Relabel.apply(logits, _native_logits(single, weight, bias))
    elif bias is not None:
        logits = _Relabel.apply(logits, bias.to(logits.dtype).expand_as(logits))
    grad_attention, grad_logits = _multiply_backward_graph(
        grad, attention, logits, need_attention, need_single or need_weight or need_bias
    )
    if grad_logits is None:
        return grad_attention, None, None, None
    grad_single, grad_weight = _projection_linear_gradients(
        grad_logits, single, weight, need_single, need_weight, wide_weight=wide_weight
    )
    grad_bias = projection_bias_gradient(grad_logits) if need_bias else None
    return grad_attention, grad_single, grad_weight, grad_bias


@torch.library.custom_op(
    "oops::_attention_gate_projection_forward",
    mutates_args=(),
    device_types="cuda",
    schema="(Tensor attention, Tensor single, Tensor weight, Tensor? bias, str precision) -> (Tensor, Tensor)",
)
def _attention_gate_projection_forward(
    attention: Tensor, single: Tensor, weight: Tensor, bias: Tensor | None, precision: str
) -> tuple[Tensor, Tensor]:
    require_triton_dot_precision(_OPERATOR, single.dtype, None, precision)
    return _projection_forward_impl(attention, single, weight, bias, precision)


@_attention_gate_projection_forward.register_fake
def _attention_gate_projection_forward_fake(
    attention: Tensor, single: Tensor, weight: Tensor, bias: Tensor | None, precision: str
) -> tuple[Tensor, Tensor]:
    del attention, bias, precision
    output = single.new_empty(_gated_shape(single, weight))
    return output, torch.empty_like(output)


@torch.library.custom_op(
    "oops::_attention_gate_projection_inference",
    mutates_args=(),
    device_types="cuda",
    schema="(Tensor attention, Tensor single, Tensor weight, Tensor? bias, str precision) -> Tensor",
)
def _attention_gate_projection_inference(
    attention: Tensor, single: Tensor, weight: Tensor, bias: Tensor | None, precision: str
) -> Tensor:
    require_triton_dot_precision(_OPERATOR, single.dtype, None, precision)
    return _projection_inference_impl(attention, single, weight, bias, precision)


@_attention_gate_projection_inference.register_fake
def _attention_gate_projection_inference_fake(
    attention: Tensor, single: Tensor, weight: Tensor, bias: Tensor | None, precision: str
) -> Tensor:
    del attention, bias, precision
    return single.new_empty(_gated_shape(single, weight))


@torch.library.custom_op(
    "oops::_attention_gate_multiply_backward",
    mutates_args=(),
    device_types="cuda",
    schema=(
        "(Tensor grad, Tensor attention, Tensor logits, bool need_attention, bool need_logits) " "-> (Tensor?, Tensor?)"
    ),
)
def _attention_gate_multiply_backward(
    grad: Tensor, attention: Tensor, logits: Tensor, need_attention: bool, need_logits: bool
) -> tuple[Tensor | None, Tensor | None]:
    return _attention_gate_multiply_backward_impl(grad, attention, logits, need_attention, need_logits)


@_attention_gate_multiply_backward.register_fake
def _attention_gate_multiply_backward_fake(
    grad: Tensor, attention: Tensor, logits: Tensor, need_attention: bool, need_logits: bool
) -> tuple[Tensor | None, Tensor | None]:
    del grad
    return (
        attention.new_empty(attention.shape) if need_attention else None,
        logits.new_empty(logits.shape) if need_logits else None,
    )


@torch.library.custom_op(
    "oops::_attention_gate_linear_backward",
    mutates_args=(),
    device_types="cuda",
    schema=(
        "(Tensor grad_logits, Tensor single, Tensor weight, bool need_single, bool need_weight) "
        "-> (Tensor?, Tensor?)"
    ),
)
def _attention_gate_linear_backward(
    grad_logits: Tensor, single: Tensor, weight: Tensor, need_single: bool, need_weight: bool
) -> tuple[Tensor | None, Tensor | None]:
    return _projection_linear_gradients(grad_logits, single, weight, need_single, need_weight)


@_attention_gate_linear_backward.register_fake
def _attention_gate_linear_backward_fake(
    grad_logits: Tensor, single: Tensor, weight: Tensor, need_single: bool, need_weight: bool
) -> tuple[Tensor | None, Tensor | None]:
    del grad_logits
    return (
        single.new_empty(single.shape) if need_single else None,
        weight.new_empty(weight.shape) if need_weight else None,
    )


@torch.library.custom_op(
    "oops::_attention_gate_projection_backward_single",
    mutates_args=(),
    device_types="cuda",
    schema=("(Tensor grad, Tensor attention, Tensor weight, Tensor logits, bool need_attention) -> (Tensor?, Tensor)"),
)
def _attention_gate_projection_backward_single(
    grad: Tensor, attention: Tensor, weight: Tensor, logits: Tensor, need_attention: bool
) -> tuple[Tensor | None, Tensor]:
    return _projection_backward_single_impl(grad, attention, weight, logits, need_attention)


@_attention_gate_projection_backward_single.register_fake
def _attention_gate_projection_backward_single_fake(
    grad: Tensor, attention: Tensor, weight: Tensor, logits: Tensor, need_attention: bool
) -> tuple[Tensor | None, Tensor]:
    return (
        attention.new_empty(attention.shape) if need_attention else None,
        logits.new_empty((*grad.shape[:-1], weight.shape[1])),
    )


def _projection_setup_context(ctx, inputs, output) -> None:
    attention, single, weight, bias, _precision = inputs
    _gated, logits = output
    _save_projection_context(ctx, attention, single, weight, bias, logits)
    ctx.mark_non_differentiable(logits)
    ctx.set_materialize_grads(False)


def _save_projection_context(
    ctx, attention: Tensor, single: Tensor, weight: Tensor, bias: Tensor | None, logits: Tensor
) -> None:
    need_linear = ctx.needs_input_grad[1] or ctx.needs_input_grad[2]
    need_bias = ctx.needs_input_grad[3]
    ctx.attention_features = attention.shape[-2:]
    ctx.save_for_backward(
        attention if need_linear or need_bias else None,
        single if need_linear else None,
        weight if need_linear else None,
        bias if need_bias else None,
        logits,
    )


def _projection_saved_tensors(ctx) -> tuple[Tensor, Tensor, Tensor, Tensor | None, Tensor]:
    attention, single, weight, bias, logits = ctx.saved_tensors
    if attention is None:
        attention = logits.unflatten(-1, ctx.attention_features)
    if single is None:
        single = weight = logits
    return attention, single, weight, bias, logits


def _projection_autograd_backward(ctx, grad: Tensor | None, _grad_logits: Tensor | None):
    if grad is None:
        return None, None, None, None, None
    attention, single, weight, bias, logits = _projection_saved_tensors(ctx)
    needs = tuple(ctx.needs_input_grad[:4])
    if torch.is_grad_enabled():
        return (*_projection_backward_graph(grad, attention, single, weight, bias, logits, *needs), None)
    need_attention, need_single, need_weight, need_bias = needs
    if need_single and not need_weight and not need_bias and _can_fuse_backward_single(logits, weight):
        grad_attention, grad_single = _attention_gate_projection_backward_single(
            grad, attention, weight, logits, need_attention
        )
        return grad_attention, grad_single, None, None, None
    grad_attention, grad_logits = _attention_gate_multiply_backward(
        grad, attention, logits, need_attention, need_single or need_weight or need_bias
    )
    if grad_logits is None:
        return grad_attention, None, None, None, None
    grad_single = grad_weight = None
    if need_single or need_weight:
        grad_single, grad_weight = _attention_gate_linear_backward(
            grad_logits, single, weight, need_single, need_weight
        )
    grad_bias = projection_bias_gradient(grad_logits) if need_bias else None
    return grad_attention, grad_single, grad_weight, grad_bias, None


torch.library.register_autograd(
    _attention_gate_projection_forward, _projection_autograd_backward, setup_context=_projection_setup_context
)


class _GateProjection(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        attention: Tensor,
        single: Tensor,
        weight: Tensor,
        bias: Tensor | None,
        precision: str,
        problem: GateProjectionProblem,
    ) -> Tensor:
        prepared_weight = weight if weight.dtype == single.dtype else weight.to(single.dtype)
        ctx.wide_weight = weight.dtype != prepared_weight.dtype
        output, logits = _projection_forward_impl(attention, single, prepared_weight, bias, precision, problem)
        _save_projection_context(ctx, attention, single, weight, bias, logits)
        return output

    @staticmethod
    def backward(ctx, grad: Tensor):
        attention, single, weight, bias, logits = _projection_saved_tensors(ctx)
        ctx.maybe_clear_saved_tensors()
        needs = tuple(ctx.needs_input_grad[:4])
        if ctx.wide_weight and (needs[1] or needs[2]):
            weight = weight.to(single.dtype)
        if torch.is_grad_enabled():
            return (
                *_projection_backward_graph(
                    grad, attention, single, weight, bias, logits, *needs, wide_weight=ctx.wide_weight
                ),
                None,
                None,
            )
        gradients = _projection_backward_impl(
            grad, attention, single, weight, logits, *needs, wide_weight=ctx.wide_weight
        )
        return *gradients, None, None
