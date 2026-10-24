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
    compact_shape,
    needs_grad,
    plain_tensor_call,
    restore_compact_view,
    unsupported,
)

from .dispatch import (
    _launch_grouped_mm_amp_forward,
    grouped_mm_backward,
    grouped_mm_forward,
)


def _live(input: Tensor, weight: Tensor) -> int:
    return torch.sym_min(input.numel(), 1) * torch.sym_min(weight.numel(), 1)


@torch.library.custom_op("oops::_grouped_mm_project_forward", mutates_args=(), device_types="cuda")
def _grouped_mm_forward(
    input: Tensor,
    weight: Tensor,
    row_offsets: Tensor,
    input_precision: str,
    native_matmul_state: int,
    prepared_dtype: torch.dtype | None,
) -> Tensor:
    return grouped_mm_forward(
        input, weight, row_offsets, input_precision, native_matmul_state, prepared_dtype=prepared_dtype
    )


@_grouped_mm_forward.register_fake
def _grouped_mm_forward_fake(
    input: Tensor,
    weight: Tensor,
    row_offsets: Tensor,
    input_precision: str,
    native_matmul_state: int,
    prepared_dtype: torch.dtype | None,
) -> Tensor:
    return torch.empty((input.shape[0], weight.shape[1]), device=input.device, dtype=prepared_dtype or input.dtype)


@torch.library.custom_op(
    "oops::_grouped_mm_project_backward",
    mutates_args=(),
    device_types="cuda",
    schema=(
        "(Tensor upstream, Tensor? input, Tensor? weight, Tensor? row_offsets, str input_precision, "
        "int native_matmul_state, SymInt live, SymInt[] input_shape, SymInt[] weight_shape, "
        "ScalarType dtype, ScalarType input_dtype, bool need_grad_input, bool need_grad_weight) -> (Tensor?, Tensor?)"
    ),
)
def _grouped_mm_backward(
    upstream,
    input,
    weight,
    row_offsets,
    input_precision,
    native_matmul_state,
    live,
    input_shape,
    weight_shape,
    dtype,
    input_dtype,
    need_grad_input,
    need_grad_weight,
):
    return grouped_mm_backward(
        upstream,
        input,
        weight,
        row_offsets,
        input_precision,
        native_matmul_state,
        live,
        dtype,
        input_dtype,
        need_grad_input,
        need_grad_weight,
    )


@_grouped_mm_backward.register_fake
def _grouped_mm_backward_fake(
    upstream,
    input,
    weight,
    row_offsets,
    input_precision,
    native_matmul_state,
    live,
    input_shape,
    weight_shape,
    dtype,
    input_dtype,
    need_grad_input,
    need_grad_weight,
):
    shapes = (input_shape, weight_shape)
    return tuple(
        upstream.new_empty(compact_shape(shape, live), dtype=grad_dtype) if needed else None
        for shape, grad_dtype, needed in zip(
            shapes, (input_dtype, dtype), (need_grad_input, need_grad_weight), strict=True
        )
    )


def _save_context(ctx, input, weight, row_offsets, precision, native_state, dtype, *, snapshots=(None, None)):
    ctx.input_precision, ctx.native_matmul_state, ctx.dtype = precision, native_state, dtype
    ctx.live = _live(input, weight)
    ctx.shapes = (input.shape, weight.shape)
    ctx.dtypes = (input.dtype, weight.dtype)
    needed = ctx.needs_input_grad[1], ctx.needs_input_grad[0]
    no_work = statically_known_true(ctx.live == 0)
    operands = tuple(
        (value if snapshot is None else snapshot) if need and not no_work else None
        for value, snapshot, need in zip((input, weight), snapshots, needed, strict=True)
    )
    ctx.save_for_backward(*operands, None if no_work else row_offsets)
    ctx.set_materialize_grads(False)


def _setup_context(ctx, inputs, output):
    input, weight, row_offsets, precision, native_state, dtype = inputs
    _save_context(ctx, input, weight, row_offsets, precision, native_state, dtype or input.dtype)


def _gradients(ctx, upstream, *, eager=False):
    if upstream is None:
        return None, None
    if torch.is_grad_enabled():
        raise unsupported("grouped_mm", "supports first-order reverse-mode differentiation only")
    input, weight, offsets = ctx.saved_tensors
    options = ctx.input_precision, ctx.native_matmul_state, ctx.live
    output = ctx.dtype, ctx.dtypes[0], *ctx.needs_input_grad[:2]
    if eager:
        gradients = grouped_mm_backward(upstream, input, weight, offsets, *options, *output)
    else:
        gradients = _grouped_mm_backward(upstream, input, weight, offsets, *options, *ctx.shapes, *output)
    result = []
    for gradient, shape, dtype in zip(gradients, ctx.shapes, ctx.dtypes, strict=True):
        if gradient is not None:
            gradient = gradient.to(dtype)
            if not statically_known_true(ctx.live == 1):
                gradient = restore_compact_view(gradient, shape, ctx.live)
        result.append(gradient)
    return tuple(result)


def _registered_backward(ctx, upstream):
    return *_gradients(ctx, upstream), None, None, None, None


_grouped_mm_forward.register_autograd(_registered_backward, setup_context=_setup_context)


@torch.library.custom_op(
    "oops::_grouped_mm_amp_project_forward",
    mutates_args=(),
    device_types="cuda",
    schema=(
        "(Tensor input, Tensor weight, Tensor row_offsets, str input_precision, int native_matmul_state, "
        "ScalarType dtype, bool keep_input, bool keep_weight, bool compact) -> (Tensor, Tensor?, Tensor?)"
    ),
)
def _grouped_mm_amp_forward(
    input,
    weight,
    row_offsets,
    input_precision,
    native_matmul_state,
    dtype,
    keep_input,
    keep_weight,
    compact,
):
    return _launch_grouped_mm_amp_forward(
        input, weight, row_offsets, input_precision, native_matmul_state, dtype, keep_input, keep_weight, compact
    )


@_grouped_mm_amp_forward.register_fake
def _grouped_mm_amp_forward_fake(
    input,
    weight,
    row_offsets,
    input_precision,
    native_matmul_state,
    dtype,
    keep_input,
    keep_weight,
    compact,
):
    output = _grouped_mm_forward_fake(input, weight, row_offsets, input_precision, native_matmul_state, dtype)
    live = _live(input, weight)
    snapshots = tuple(
        (
            (
                value.new_empty(compact_shape(value.shape, live), dtype=dtype)
                if compact
                else torch.empty_like(value, dtype=dtype)
            )
            if needed
            else None
        )
        for value, needed in zip((input, weight), (keep_input, keep_weight), strict=True)
    )
    return output, *snapshots


def _setup_amp_context(ctx, inputs, output):
    input, weight, offsets, precision, native_state, dtype, *_ = inputs
    _, *snapshots = output
    ctx.mark_non_differentiable(*(value for value in snapshots if value is not None))
    _save_context(ctx, input, weight, offsets, precision, native_state, dtype, snapshots=snapshots)


def _registered_amp_backward(ctx, upstream, _grad_cast_input, _grad_cast_weight):
    return *_gradients(ctx, upstream), *((None,) * 7)


_grouped_mm_amp_forward.register_autograd(_registered_amp_backward, setup_context=_setup_amp_context)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in ("_grouped_mm_project_forward", "_grouped_mm_project_backward", "_grouped_mm_amp_project_forward"):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)


def triton_grouped_mm(
    input: Tensor,
    weight: Tensor,
    row_offsets: Tensor,
    input_precision: str,
    native_matmul_state: int,
    prepared_dtype: torch.dtype | None,
) -> Tensor:
    if plain_tensor_call(input, weight, row_offsets):
        if needs_grad(input, weight):
            return _EagerGroupedMM.apply(
                input, weight, row_offsets, input_precision, native_matmul_state, prepared_dtype
            )
        return grouped_mm_forward(
            input, weight, row_offsets, input_precision, native_matmul_state, prepared_dtype=prepared_dtype
        )
    if prepared_dtype is not None and needs_grad(input, weight):
        return triton_grouped_mm_amp(input, weight, row_offsets, input_precision, native_matmul_state, prepared_dtype)
    return _grouped_mm_forward(input, weight, row_offsets, input_precision, native_matmul_state, prepared_dtype)


def triton_grouped_mm_amp(
    input: Tensor,
    weight: Tensor,
    row_offsets: Tensor,
    input_precision: str,
    native_matmul_state: int,
    dtype: torch.dtype,
) -> Tensor:
    args = (input, weight, row_offsets, input_precision, native_matmul_state, dtype)
    if needs_grad(input, weight):
        keep_input = weight.requires_grad and input.dtype != dtype
        keep_weight = input.requires_grad and weight.dtype != dtype
        compact = not statically_known_true(_live(input, weight) == 1)
        return _grouped_mm_amp_forward(*args, keep_input, keep_weight, compact)[0]
    return _grouped_mm_forward(*args)


class _EagerGroupedMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, weight, row_offsets, input_precision, native_matmul_state, prepared_dtype):
        options = input, weight, row_offsets, input_precision, native_matmul_state
        snapshots = (None, None)
        if prepared_dtype is None:
            output = grouped_mm_forward(*options)
        else:
            keep_input = ctx.needs_input_grad[1] and input.dtype != prepared_dtype
            keep_weight = ctx.needs_input_grad[0] and weight.dtype != prepared_dtype
            output, input_snapshot, weight_snapshot = _launch_grouped_mm_amp_forward(
                *options, prepared_dtype, keep_input, keep_weight, False
            )
            snapshots = input_snapshot, weight_snapshot
        _save_context(ctx, *options, prepared_dtype or input.dtype, snapshots=snapshots)
        return output

    @staticmethod
    def backward(ctx, upstream):
        return *_gradients(ctx, upstream, eager=True), None, None, None, None
