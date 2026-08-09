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
from torch._subclasses.fake_tensor import is_fake
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    compact_shape,
    empty_contiguous,
    is_external_fake,
    plain_tensor_call,
    require_native_matmul_precision_state,
    restore_compact_gradients,
)

from .generic import _transition_backward_impl, _transition_forward_impl


def triton_transition(
    input: Tensor,
    weights: tuple[Tensor, ...],
    input_norm_eps: float,
    native_matmul_state: int,
    guard_native_matmul_state: bool,
    deferred_dtype: torch.dtype | None,
) -> Tensor:
    input_norm_weight, input_norm_bias, gate_weight, up_weight, down_weight = weights
    if plain_tensor_call(input, *weights):
        if not torch.is_grad_enabled() or not any(value.requires_grad for value in (input, *weights)):
            return _transition_forward_impl(
                input,
                input_norm_weight,
                input_norm_bias,
                gate_weight,
                up_weight,
                down_weight,
                input_norm_eps,
                native_matmul_state,
                False,
                deferred_dtype,
            )
        return _Transition.apply(input, *weights, input_norm_eps, native_matmul_state, deferred_dtype)
    return _transition_forward(
        input,
        input_norm_weight,
        input_norm_bias,
        gate_weight,
        up_weight,
        down_weight,
        input_norm_eps,
        native_matmul_state,
        guard_native_matmul_state,
        deferred_dtype,
    )


def _live(input: Tensor, gate_weight: Tensor) -> int:
    return torch.sym_min(input.numel(), 1) * torch.sym_min(gate_weight.shape[0], 1)


_TRANSITION_FORWARD_SCHEMA = (
    "(Tensor input, Tensor input_norm_weight, Tensor input_norm_bias, Tensor gate_weight, "
    "Tensor up_weight, Tensor down_weight, float input_norm_eps, "
    "int native_matmul_state, bool guard_native_matmul_state, "
    "ScalarType? deferred_dtype) "
    "-> Tensor"
)


@torch.library.custom_op(
    "oops::_transition_forward_cuda",
    mutates_args=(),
    device_types="cuda",
    schema=_TRANSITION_FORWARD_SCHEMA,
)
def _transition_forward(
    input: Tensor,
    input_norm_weight: Tensor,
    input_norm_bias: Tensor,
    gate_weight: Tensor,
    up_weight: Tensor,
    down_weight: Tensor,
    input_norm_eps: float,
    native_matmul_state: int,
    guard_native_matmul_state: bool,
    deferred_dtype: torch.dtype | None,
) -> Tensor:
    return _transition_forward_impl(
        input,
        input_norm_weight,
        input_norm_bias,
        gate_weight,
        up_weight,
        down_weight,
        input_norm_eps,
        native_matmul_state,
        guard_native_matmul_state,
        deferred_dtype,
    )


@torch.library.register_fake(_transition_forward)
def _transition_forward_fake(
    input: Tensor,
    input_norm_weight: Tensor,
    input_norm_bias: Tensor,
    gate_weight: Tensor,
    up_weight: Tensor,
    down_weight: Tensor,
    input_norm_eps: float,
    native_matmul_state: int,
    guard_native_matmul_state: bool,
    deferred_dtype: torch.dtype | None,
) -> Tensor:
    del input_norm_weight, input_norm_bias, up_weight, input_norm_eps, native_matmul_state, guard_native_matmul_state
    return empty_contiguous(
        (*input.shape[:-1], down_weight.shape[0]), device=input.device, dtype=deferred_dtype or gate_weight.dtype
    )


def _save_transition_operands(ctx, operands):
    input, norm_weight, norm_bias, gate, up, down = operands
    ctx.empty_metadata = None
    if not is_fake(input) and statically_known_true((input.numel() == 0) | (gate.shape[0] == 0)):
        ctx.empty_metadata = tuple((value.shape, value.dtype) for value in operands)
        return
    needs = ctx.needs_input_grad[:6]
    ctx.down_metadata = None
    if not any(needs[:5]):
        ctx.down_metadata = (down.shape, down.dtype)
        down = None
    ctx.up_metadata = None
    if needs[4] and sum(needs) == 1:
        ctx.up_metadata = (up.shape, up.dtype)
        up = None
    ctx.save_for_backward(input, norm_weight, norm_bias, gate, up, down)


def _empty_transition_gradients(ctx, upstream, native_matmul_state):
    require_native_matmul_precision_state("transition", native_matmul_state)
    return tuple(
        torch.zeros((), dtype=dtype, device=upstream.device).expand(shape) if needed else None
        for (shape, dtype), needed in zip(ctx.empty_metadata, ctx.needs_input_grad[:6], strict=True)
    )


def _load_transition_operands(ctx):
    input, norm_weight, norm_bias, gate, up, down = ctx.saved_tensors
    if down is None:
        shape, dtype = ctx.down_metadata
        down = torch.empty((), device=input.device, dtype=dtype).expand(shape)
    if ctx.up_metadata is not None:
        shape, dtype = ctx.up_metadata
        up = torch.empty((), device=input.device, dtype=dtype).expand(shape)
    return input, norm_weight, norm_bias, gate, up, down


def _restore_transition_gradients(gradients, operands):
    return restore_compact_gradients(gradients, operands, _live(operands[0], operands[3]))


def _transition_forward_setup_context(ctx, inputs, output) -> None:
    del output
    (
        input,
        input_norm_weight,
        input_norm_bias,
        gate_weight,
        up_weight,
        down_weight,
        input_norm_eps,
        native_matmul_state,
        guard_native_matmul_state,
        deferred_dtype,
    ) = inputs
    ctx.set_materialize_grads(False)
    # Capture this flag in forward; is_compiling() is false while backward is traced.
    ctx.compiled_forward = guard_native_matmul_state
    _save_transition_operands(ctx, (input, input_norm_weight, input_norm_bias, gate_weight, up_weight, down_weight))
    ctx.input_norm_eps = input_norm_eps
    ctx.native_matmul_state = native_matmul_state
    ctx.deferred_dtype = deferred_dtype


# Gradient-demand flags cross the opaque ABI; optional outputs retain input-slot order.
_TRANSITION_BACKWARD_SCHEMA = (
    "(Tensor upstream, Tensor input, Tensor input_norm_weight, Tensor input_norm_bias, "
    "Tensor gate_weight, Tensor up_weight, Tensor down_weight, float input_norm_eps, "
    "int native_matmul_state, ScalarType? deferred_dtype, "
    "bool need_grad_input, bool need_grad_norm_weight, bool need_grad_norm_bias, "
    "bool need_grad_gate_weight, bool need_grad_up_weight, bool need_grad_down_weight) "
    "-> (Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?)"
)


@torch.library.custom_op(
    "oops::_transition_backward_cuda",
    mutates_args=(),
    device_types="cuda",
    schema=_TRANSITION_BACKWARD_SCHEMA,
)
def _transition_backward(
    upstream: Tensor,
    input: Tensor,
    input_norm_weight: Tensor,
    input_norm_bias: Tensor,
    gate_weight: Tensor,
    up_weight: Tensor,
    down_weight: Tensor,
    input_norm_eps: float,
    native_matmul_state: int,
    deferred_dtype: torch.dtype | None,
    need_grad_input: bool,
    need_grad_norm_weight: bool,
    need_grad_norm_bias: bool,
    need_grad_gate_weight: bool,
    need_grad_up_weight: bool,
    need_grad_down_weight: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    return _transition_backward_impl(
        upstream,
        input,
        input_norm_weight,
        input_norm_bias,
        gate_weight,
        up_weight,
        down_weight,
        input_norm_eps,
        native_matmul_state,
        deferred_dtype,
        need_grad_input,
        need_grad_norm_weight,
        need_grad_norm_bias,
        need_grad_gate_weight,
        need_grad_up_weight,
        need_grad_down_weight,
    )


@torch.library.register_fake(_transition_backward)
def _transition_backward_fake(
    upstream: Tensor,
    input: Tensor,
    input_norm_weight: Tensor,
    input_norm_bias: Tensor,
    gate_weight: Tensor,
    up_weight: Tensor,
    down_weight: Tensor,
    input_norm_eps: float,
    native_matmul_state: int,
    deferred_dtype: torch.dtype | None,
    need_grad_input: bool,
    need_grad_norm_weight: bool,
    need_grad_norm_bias: bool,
    need_grad_gate_weight: bool,
    need_grad_up_weight: bool,
    need_grad_down_weight: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    del upstream, input_norm_eps, native_matmul_state, deferred_dtype
    live = _live(input, gate_weight)
    operands = input, input_norm_weight, input_norm_bias, gate_weight, up_weight, down_weight
    needs = (
        need_grad_input,
        need_grad_norm_weight,
        need_grad_norm_bias,
        need_grad_gate_weight,
        need_grad_up_weight,
        need_grad_down_weight,
    )
    dx, dnw, dnb, dg, du, dd = (
        value.new_empty(compact_shape(value.shape, live)) if need else None
        for value, need in zip(operands, needs, strict=True)
    )
    return dx, dnw, dnb, dg, du, dd


def _transition_forward_autograd_backward(ctx, upstream: Tensor | None):
    if upstream is None:
        return (None,) * 10
    if ctx.empty_metadata is not None:
        return (*_empty_transition_gradients(ctx, upstream, ctx.native_matmul_state), None, None, None, None)
    input, input_norm_weight, input_norm_bias, gate_weight, up_weight, down_weight = _load_transition_operands(ctx)
    ctx.maybe_clear_saved_tensors()
    (
        need_grad_input,
        need_grad_norm_weight,
        need_grad_norm_bias,
        need_grad_gate_weight,
        need_grad_up_weight,
        need_grad_down_weight,
    ) = ctx.needs_input_grad[:6]
    input_type = type(input)
    semantic_boundary = ctx.compiled_forward or (
        input_type is not Tensor and input_type is not torch.nn.Parameter and is_external_fake(input)
    )
    backward = _transition_backward if semantic_boundary else _transition_backward_impl
    grads = backward(
        upstream,
        input,
        input_norm_weight,
        input_norm_bias,
        gate_weight,
        up_weight,
        down_weight,
        ctx.input_norm_eps,
        ctx.native_matmul_state,
        ctx.deferred_dtype,
        need_grad_input,
        need_grad_norm_weight,
        need_grad_norm_bias,
        need_grad_gate_weight,
        need_grad_up_weight,
        need_grad_down_weight,
    )
    operands = input, input_norm_weight, input_norm_bias, gate_weight, up_weight, down_weight
    grads = _restore_transition_gradients(grads, operands)
    return (*grads, None, None, None, None)


torch.library.register_autograd(
    _transition_forward,
    _transition_forward_autograd_backward,
    setup_context=_transition_forward_setup_context,
)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in ("_transition_forward_cuda", "_transition_backward_cuda"):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)


class _Transition(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, norm_weight, norm_bias, gate, up, down, eps, precision, deferred_dtype):
        result = _transition_forward_impl(
            input, norm_weight, norm_bias, gate, up, down, eps, precision, False, deferred_dtype
        )
        _save_transition_operands(ctx, (input, norm_weight, norm_bias, gate, up, down))
        ctx.eps, ctx.precision = eps, precision
        ctx.deferred_dtype = deferred_dtype
        return result

    @staticmethod
    def backward(ctx, upstream):
        if ctx.empty_metadata is not None:
            return (*_empty_transition_gradients(ctx, upstream, ctx.precision), None, None, None)
        operands = _load_transition_operands(ctx)
        gradients = _transition_backward_impl(
            upstream,
            *operands,
            ctx.eps,
            ctx.precision,
            ctx.deferred_dtype,
            *ctx.needs_input_grad[:6],
        )
        gradients = _restore_transition_gradients(gradients, operands)
        return (*gradients, None, None, None)
