# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
from torch import Tensor
from torch._subclasses.fake_tensor import is_fake
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.matmul.triton import resolve_grouped_mm_precisions
from oops.runtime import (
    compact_shape,
    empty_contiguous,
    needs_grad,
    plain_tensor_call,
    require_native_matmul_precision_state,
    restore_compact_gradients,
    unsupported,
)

from .generic import (
    ActivationConsumer,
    WeightAccumulators,
    _backward_impl,
    _cast_operand,
    _forward_impl,
    _prepare_input,
)


def _live(input: Tensor, gate_weight: Tensor) -> int:
    return torch.sym_min(input.numel(), 1) * torch.sym_min(gate_weight.numel(), 1)


@torch.library.custom_op("oops::_swiglu_forward_cuda", mutates_args=(), device_types="cuda")
def _forward(
    input: Tensor,
    gate_weight: Tensor,
    up_weight: Tensor,
    down_weight: Tensor,
    row_offsets: Tensor | None,
    precision: str,
    state: int,
    deferred_dtype: torch.dtype | None,
) -> Tensor:
    return _forward_impl(input, gate_weight, up_weight, down_weight, row_offsets, precision, state, deferred_dtype)


@_forward.register_fake
def _forward_fake(input, gate_weight, up_weight, down_weight, row_offsets, precision, state, deferred_dtype):
    del gate_weight, up_weight, down_weight, row_offsets, precision, state
    return empty_contiguous(input.shape, device=input.device, dtype=deferred_dtype or input.dtype)


@torch.library.custom_op(
    "oops::_swiglu_backward_cuda",
    mutates_args=(),
    device_types="cuda",
    schema=(
        "(Tensor upstream, Tensor input, Tensor gate_weight, Tensor up_weight, Tensor down_weight, "
        "Tensor? row_offsets, str precision, int state, ScalarType? deferred_dtype, "
        "bool need_input, bool need_gate_weight, "
        "bool need_up_weight, bool need_down_weight) -> (Tensor?, Tensor?, Tensor?, Tensor?)"
    ),
)
def _backward(
    upstream: Tensor,
    input: Tensor,
    gate_weight: Tensor,
    up_weight: Tensor,
    down_weight: Tensor,
    row_offsets: Tensor | None,
    precision: str,
    state: int,
    deferred_dtype: torch.dtype | None,
    need_input: bool,
    need_gate_weight: bool,
    need_up_weight: bool,
    need_down_weight: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    dx, dg, du, dd = _backward_impl(
        upstream,
        input,
        gate_weight,
        up_weight,
        down_weight,
        row_offsets,
        precision,
        state,
        deferred_dtype,
        (need_input, need_gate_weight, need_up_weight, need_down_weight),
    )
    return (
        dx.contiguous() if dx is not None else None,
        dg.contiguous() if dg is not None else None,
        du.contiguous() if du is not None else None,
        dd.contiguous() if dd is not None else None,
    )


@_backward.register_fake
def _backward_fake(
    upstream, input, gate_weight, up_weight, down_weight, row_offsets, precision, state, deferred_dtype, *needs
):
    del upstream, row_offsets, precision, state, deferred_dtype
    live = _live(input, gate_weight)
    return tuple(
        value.new_empty(compact_shape(value.shape, live)) if needed else None
        for value, needed in zip((input, gate_weight, up_weight, down_weight), needs, strict=True)
    )


def _setup_context(ctx, inputs, output):
    del output
    input, gate_weight, up_weight, down_weight, row_offsets = inputs[:5]
    ctx.empty_metadata = None
    ctx.up_metadata = None
    ctx.down_metadata = None
    if not is_fake(input) and statically_known_true((input.numel() == 0) | (gate_weight.numel() == 0)):
        ctx.empty_metadata = tuple((source.shape, source.dtype) for source in inputs[:4])
    else:
        need_input, need_gate, need_up, need_down = ctx.needs_input_grad[:4]
        if not (need_input or need_gate or need_down):
            ctx.up_metadata = (up_weight.shape, up_weight.dtype)
            up_weight = None
        if not (need_input or need_gate or need_up):
            ctx.down_metadata = (down_weight.shape, down_weight.dtype)
            down_weight = None
        ctx.save_for_backward(input, gate_weight, up_weight, down_weight, row_offsets)
    ctx.precision, ctx.state, ctx.deferred_dtype = inputs[5:]
    ctx.plain = False
    ctx.set_materialize_grads(False)


def _autograd_backward(ctx, upstream):
    if torch.is_grad_enabled():
        raise unsupported("swiglu", "does not support higher-order AD")
    if upstream is None:
        return (None,) * 8
    if ctx.empty_metadata is not None:
        require_native_matmul_precision_state("swiglu", ctx.state)
        gradients = tuple(
            torch.zeros((), dtype=dtype, device=upstream.device).expand(shape) if needed else None
            for (shape, dtype), needed in zip(ctx.empty_metadata, ctx.needs_input_grad[:4], strict=True)
        )
        return *gradients, None, None, None, None
    input, gate_weight, up_weight, down_weight, row_offsets = ctx.saved_tensors
    if up_weight is None:
        shape, dtype = ctx.up_metadata
        up_weight = torch.empty((), device=upstream.device, dtype=dtype).expand(shape)
    if down_weight is None:
        shape, dtype = ctx.down_metadata
        down_weight = torch.empty((), device=upstream.device, dtype=dtype).expand(shape)
    args = (
        upstream,
        input,
        gate_weight,
        up_weight,
        down_weight,
        row_offsets,
        ctx.precision,
        ctx.state,
        ctx.deferred_dtype,
    )
    needs = ctx.needs_input_grad[:4]
    grads = _backward_impl(*args, needs) if ctx.plain else _backward(*args, *needs)
    operands = input, gate_weight, up_weight, down_weight
    return *restore_compact_gradients(grads, operands, _live(input, gate_weight)), None, None, None, None


_forward.register_autograd(_autograd_backward, setup_context=_setup_context)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in ("_swiglu_forward_cuda", "_swiglu_backward_cuda"):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)


def run_swiglu(
    input: Tensor,
    gate_weight: Tensor,
    up_weight: Tensor,
    down_weight: Tensor,
    row_offsets: Tensor | None = None,
    *,
    dtype: torch.dtype,
) -> Tensor:
    precision, state = resolve_grouped_mm_precisions(dtype)
    values = input, gate_weight, up_weight, down_weight
    nonempty = statically_known_true((input.numel() > 0) & (gate_weight.numel() > 0))
    deferred_dtype = None
    if nonempty:
        values = (
            _prepare_input(input, dtype),
            _cast_operand(gate_weight, dtype),
            _cast_operand(up_weight, dtype),
            _cast_operand(down_weight, dtype),
        )
    elif any(value.dtype != dtype for value in values):
        deferred_dtype = dtype
    operands = (*values, row_offsets)
    args = (*operands, precision, state, deferred_dtype)
    if plain_tensor_call(*operands):
        result = _SwiGLU.apply(*args) if needs_grad(*operands) else _forward_impl(*args)
    else:
        result = _forward(*args)
    return result.reshape(input.shape) if nonempty else result


def grouped_swiglu_forward_(
    input: Tensor,
    gate_weight: Tensor,
    up_weight: Tensor,
    down_weight: Tensor,
    row_offsets: Tensor,
    precision: str,
    state: int,
) -> Tensor:
    r"""Overwrite an owned packed route page with its updates after the gate and up projections."""
    return _forward_impl(
        input, gate_weight, up_weight, down_weight, row_offsets, precision, state, None, owned_page=True
    )


def grouped_swiglu_backward(
    upstream: Tensor,
    input: Tensor,
    gate_weight: Tensor,
    up_weight: Tensor,
    down_weight: Tensor,
    row_offsets: Tensor,
    needs: tuple[bool, bool, bool, bool],
    *,
    activation_consumer: ActivationConsumer | None = None,
    weight_accumulators: WeightAccumulators | None = None,
    owned_page_rows: int | None = None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    r"""Return grouped adjoints with FP32 weight gradients for routed accumulation.

    Supplied FP32 weight accumulators belong to the caller and receive this page in place.
    When ``owned_page_rows`` is supplied the caller owns the packed input and budgets
    the workspace. The input can then be overwritten by its gradient.
    """
    precision, state = resolve_grouped_mm_precisions(input.dtype)
    gradients = _backward_impl(
        upstream,
        input,
        gate_weight,
        up_weight,
        down_weight,
        row_offsets,
        precision,
        state,
        None,
        needs,
        activation_consumer=activation_consumer,
        weight_adjoint_dtype=torch.float32,
        weight_accumulators=weight_accumulators,
        owned_page_rows=owned_page_rows,
    )
    operands = input, gate_weight, up_weight, down_weight
    dx, dg, du, dd = restore_compact_gradients(gradients, operands, _live(input, gate_weight))
    return dx, dg, du, dd


class _SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *inputs):
        _setup_context(ctx, inputs, None)
        ctx.plain = True
        return _forward_impl(*inputs)

    @staticmethod
    def backward(ctx, upstream):
        return _autograd_backward(ctx, upstream)
