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

from oops.runtime import empty_contiguous, plain_tensor_call, zeros_with_dependency

from .generic import _run_forward, _run_gather


@torch.library.custom_op("oops::_indexed_reduce_forward", mutates_args=(), device_types="cuda")
def _forward(base: Tensor | None, indices: Tensor, values: Tensor, size: int, sorted_indices: bool) -> Tensor:
    return _run_forward(base, indices, values, size, sorted_indices)


@_forward.register_fake
def _forward_fake(base, indices, values, size, sorted_indices):
    del base, indices, sorted_indices
    return empty_contiguous((size, *values.shape[1:]), device=values.device, dtype=values.dtype)


def _setup_context(ctx, inputs, output):
    del output
    base, indices, values, _, sorted_indices = inputs
    _save_reduce_context(ctx, base, indices, values, sorted_indices)


def _save_reduce_context(ctx, base, indices, values, sorted_indices):
    ctx.has_base = base is not None
    ctx.sorted_indices = sorted_indices
    if ctx.needs_input_grad[2]:
        ctx.empty_values_shape = values.shape if statically_known_true(values.numel() == 0) else None
        if ctx.empty_values_shape is None:
            ctx.save_for_backward(indices)


def _backward(ctx, upstream):
    grad_values = None
    if ctx.needs_input_grad[2]:
        if ctx.empty_values_shape is None:
            (indices,) = ctx.saved_tensors
            grad_values = _gather_values(upstream, indices, ctx.sorted_indices)
        elif torch.is_grad_enabled():
            grad_values = zeros_with_dependency(upstream, ctx.empty_values_shape)
        else:
            grad_values = empty_contiguous(ctx.empty_values_shape, device=upstream.device, dtype=upstream.dtype)
    return upstream if ctx.has_base and ctx.needs_input_grad[0] else None, None, grad_values, None, None


torch.library.register_autograd(_forward, _backward, setup_context=_setup_context)


class _IndexedReduce(torch.autograd.Function):
    @staticmethod
    def forward(ctx, base, indices, values, size, sorted_indices):
        _save_reduce_context(ctx, base, indices, values, sorted_indices)
        return _run_forward(base, indices, values, size, sorted_indices)

    backward = staticmethod(_backward)


def triton_indexed_reduce(base, indices, values, size, sorted_indices):
    operands = base, indices, values, size, sorted_indices
    if not plain_tensor_call(base, indices, values):
        return _forward(*operands)
    if torch.is_grad_enabled() and (values.requires_grad or (base is not None and base.requires_grad)):
        return _IndexedReduce.apply(*operands)
    return _run_forward(*operands)


@torch.library.custom_op("oops::_indexed_gather_forward", mutates_args=(), device_types="cuda")
def _gather_forward(values: Tensor, indices: Tensor, sorted_indices: bool) -> Tensor:
    return _run_gather(values, indices)


@_gather_forward.register_fake
def _gather_fake(values, indices, sorted_indices):
    del sorted_indices
    return empty_contiguous((indices.shape[0], *values.shape[1:]), device=values.device, dtype=values.dtype)


def _gather_setup_context(ctx, inputs, output):
    values, indices, ctx.sorted_indices = inputs
    ctx.rows = values.shape[0]
    ctx.empty_values_shape = values.shape if statically_known_true(output.numel() == 0) else None
    if ctx.empty_values_shape is None:
        ctx.save_for_backward(indices)


def _gather_backward(ctx, upstream):
    if ctx.empty_values_shape is not None:
        if torch.is_grad_enabled():
            gradient = zeros_with_dependency(upstream, ctx.empty_values_shape, compact=True)
        else:
            gradient = torch.zeros((), device=upstream.device, dtype=upstream.dtype).expand(ctx.empty_values_shape)
        return gradient, None, None
    (indices,) = ctx.saved_tensors
    return triton_indexed_reduce(None, indices, upstream, ctx.rows, ctx.sorted_indices), None, None


torch.library.register_autograd(_gather_forward, _gather_backward, setup_context=_gather_setup_context)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in ("_indexed_reduce_forward", "_indexed_gather_forward"):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)


class _IndexedGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, indices, sorted_indices):
        output = _run_gather(values, indices)
        _gather_setup_context(ctx, (values, indices, sorted_indices), output)
        return output

    backward = staticmethod(_gather_backward)


def _gather_values(values, indices, sorted_indices):
    if not plain_tensor_call(values, indices):
        return _gather_forward(values, indices, sorted_indices)
    if torch.is_grad_enabled() and values.requires_grad:
        return _IndexedGather.apply(values, indices, sorted_indices)
    return _run_gather(values, indices)
