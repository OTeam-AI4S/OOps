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
        values = (_prepare_input(input, dtype), gate_weight.to(dtype), up_weight.to(dtype), down_weight.to(dtype))
    elif any(value.dtype != dtype for value in values):
        deferred_dtype = dtype
    operands = (*values, row_offsets)
    args = (*operands, precision, state, deferred_dtype)
    if plain_tensor_call(*operands):
        result = _SwiGLU.apply(*args) if needs_grad(*operands) else _forward_impl(*args)
    else:
        result = _forward(*args)
    return result.reshape(input.shape) if nonempty else result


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
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    r"""Return grouped adjoints with FP32 weight gradients for routed accumulation."""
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
