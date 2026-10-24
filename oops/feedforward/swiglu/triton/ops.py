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

from oops.matmul.triton import resolve_grouped_mm_precisions
from oops.runtime import (
    captured_native_matmul_precision_state,
    compact_shape,
    empty_contiguous,
    native_matmul_domain,
    needs_grad,
    plain_tensor_call,
    require_native_matmul_precision_state,
    restore_compact_gradients,
    unsupported,
)

from .generic import (
    _backward_impl,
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
    return empty_contiguous(input.shape, device=input.device, dtype=deferred_dtype or input.dtype)


@torch.library.custom_op(
    "oops::_swiglu_backward_cuda",
    mutates_args=(),
    device_types="cuda",
    schema=(
        "(Tensor grad, Tensor input, Tensor gate_weight, Tensor up_weight, Tensor down_weight, "
        "Tensor? row_offsets, str precision, int state, ScalarType? deferred_dtype, "
        "bool need_input, bool need_gate_weight, "
        "bool need_up_weight, bool need_down_weight) -> (Tensor?, Tensor?, Tensor?, Tensor?)"
    ),
)
def _backward(
    grad: Tensor,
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
        grad,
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
    grad, input, gate_weight, up_weight, down_weight, row_offsets, precision, state, deferred_dtype, *needs
):
    live = _live(input, gate_weight)
    return tuple(
        value.new_empty(compact_shape(value.shape, live)) if needed else None
        for value, needed in zip((input, gate_weight, up_weight, down_weight), needs, strict=True)
    )


def _setup_context(ctx, inputs, output):
    input, gate_weight, up_weight, down_weight, row_offsets = inputs[:5]
    ctx.empty_metadata = None
    ctx.up_metadata = None
    ctx.down_metadata = None
    if statically_known_true((input.numel() == 0) | (gate_weight.numel() == 0)):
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


def _autograd_backward(ctx, grad):
    if torch.is_grad_enabled():
        raise unsupported("swiglu", "does not support higher-order AD")
    if grad is None:
        return (None,) * 8
    if ctx.empty_metadata is not None:
        require_native_matmul_precision_state("swiglu", ctx.state)
        gradients = tuple(
            torch.zeros((), dtype=dtype, device=grad.device).expand(shape) if needed else None
            for (shape, dtype), needed in zip(ctx.empty_metadata, ctx.needs_input_grad[:4], strict=True)
        )
        return *gradients, None, None, None, None
    input, gate_weight, up_weight, down_weight, row_offsets = ctx.saved_tensors
    if up_weight is None:
        shape, dtype = ctx.up_metadata
        up_weight = torch.empty((), device=grad.device, dtype=dtype).expand(shape)
    if down_weight is None:
        shape, dtype = ctx.down_metadata
        down_weight = torch.empty((), device=grad.device, dtype=dtype).expand(shape)
    args = (grad, input, gate_weight, up_weight, down_weight, row_offsets, ctx.precision, ctx.state, ctx.deferred_dtype)
    needs = ctx.needs_input_grad[:4]
    grads = _backward_impl(*args, needs) if ctx.plain else _backward(*args, *needs)
    operands = input, gate_weight, up_weight, down_weight
    return *restore_compact_gradients(grads, operands, _live(input, gate_weight)), None, None, None, None


_forward.register_autograd(_autograd_backward, setup_context=_setup_context)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in ("_swiglu_forward_cuda", "_swiglu_backward_cuda"):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)


class _SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *inputs):
        _setup_context(ctx, inputs, None)
        ctx.plain = True
        return _forward_impl(*inputs)

    @staticmethod
    def backward(ctx, grad):
        return _autograd_backward(ctx, grad)


def run_swiglu(
    input: Tensor,
    gate_weight: Tensor,
    up_weight: Tensor,
    down_weight: Tensor,
    row_offsets: Tensor | None = None,
    *,
    dtype: torch.dtype,
) -> Tensor:
    if row_offsets is None:
        # FP16 accumulation can require widening dW operands to FP32.
        domains = native_matmul_domain(dtype) | native_matmul_domain(torch.float32)
        precision, state = "native", captured_native_matmul_precision_state(domains)
    else:
        precision, state = resolve_grouped_mm_precisions(dtype)
    values = input, gate_weight, up_weight, down_weight
    nonempty = statically_known_true((input.numel() > 0) & (gate_weight.numel() > 0))
    deferred_dtype = None
    if nonempty:
        values = (_prepare_input(input, dtype), *(value.to(dtype) for value in values[1:]))
        if row_offsets is not None:
            row_offsets = row_offsets.contiguous()
    elif any(value.dtype != dtype for value in values):
        deferred_dtype = dtype
    operands = (*values, row_offsets)
    args = (*operands, precision, state, deferred_dtype)
    if plain_tensor_call(*operands):
        result = _SwiGLU.apply(*args) if needs_grad(*operands) else _forward_impl(*args)
    else:
        result = _forward(*args)
    return result.reshape(input.shape) if nonempty else result
