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
from danling.tensors import NestedTensor
from torch import Tensor
from torch._dynamo.comptime import comptime

from oops.runtime import (
    empty_contiguous,
    forward_mode_active,
    functorch_transforms_active,
    is_compiling,
    native_autograd,
    packed_static_axis,
)

from . import dense, triton


def _smoothed_vector_norm_nested(vectors: NestedTensor, eps: float, keepdim: bool) -> NestedTensor:
    order = vectors.packed_dim_order
    element_rank = len(order)
    if not element_rank:
        raise ValueError("smoothed_vector_norm vectors must have at least one element axis")
    ragged = vectors.ragged_dims
    if not ragged:
        return _rectangular_norm(vectors, eps, keepdim)
    if any(axis == element_rank - 1 for axis in ragged):
        packed = vectors.values()
        dense._validate_vectors(packed)
        return _smoothed_vector_norm_ragged(vectors, packed, eps, keepdim)
    if order == tuple(range(element_rank)):
        output = dense._smoothed_vector_norm_dense(vectors.values(), eps, keepdim)
        return vectors.packed_with_static_tail(output)
    batch_dim = 0 if vectors.batch_first else 1
    element_dims = tuple(dim for dim in range(vectors.dim()) if dim != batch_dim)
    permutation = list(range(vectors.dim()))
    for packed_dim, element_dim in enumerate(order):
        permutation[element_dims[packed_dim]] = element_dims[element_dim]
    reference = vectors.permute(*permutation)
    vector_dim = packed_static_axis(vectors, element_rank - 1)
    output = dense._smoothed_vector_norm_dense(reference.values(), eps, True, axis=vector_dim)
    result = reference.packed_with_static_tail(output)
    result = result.permute(*(permutation.index(dim) for dim in range(vectors.dim())))
    return result if keepdim else result.squeeze(-1)


def _rectangular_norm(vectors: NestedTensor, eps: float, keepdim: bool) -> NestedTensor:
    order = vectors.packed_dim_order
    element_axis = vectors.dim() - 2
    packed_axis = packed_static_axis(vectors, element_axis)
    output = dense._smoothed_vector_norm_dense(vectors.values(), eps, keepdim, axis=packed_axis)
    sizes = vectors.element_sizes()[:, :-1]
    shape = list(vectors.shape)
    logical_axis = -1 if vectors.batch_first or element_axis > 0 else 0
    if keepdim:
        sizes = torch.cat((sizes, sizes.new_ones((sizes.shape[0], 1))), dim=1)
        shape[logical_axis] = 1
    else:
        order = tuple(axis for axis in order if axis != element_axis)
        del shape[logical_axis]
    return NestedTensor.from_packed(
        output,
        vectors.packed_offsets(),
        sizes,
        permutation=order,
        ragged_dims=(),
        batch_first=vectors.batch_first,
        padding_value=vectors.padding_value,
        mask_value=vectors.mask_value,
        outer_size=tuple(shape),
        validate=False,
        materialize_python_metadata=False,
        mark_dynamic=False,
    )


def _hierarchical_offsets(sizes: Tensor, axes: tuple[int, ...]) -> tuple[Tensor, ...] | None:
    if len(axes) <= 1:
        return None
    counts = sizes.new_ones(sizes.shape[0])
    offsets = []
    zero = sizes.new_zeros(1)
    for axis in axes:
        widths = sizes[:, axis]
        sizes_at_level = torch.repeat_interleave(widths, counts)
        offsets.append(torch.cat((zero, sizes_at_level.cumsum(0))))
        counts = counts * widths
    return tuple(offsets)


def _smoothed_vector_norm_ragged(vectors: NestedTensor, values: Tensor, eps: float, keepdim: bool) -> NestedTensor:
    element_rank = vectors.dim() - 1
    axis = element_rank - 1
    ragged = vectors.ragged_dims
    order = vectors.packed_dim_order
    if is_compiling():
        for dim in order:
            comptime.force_static(dim)
    axes = tuple(dim for dim in ragged if dim != axis)
    static = tuple(dim for dim in order if dim not in ragged)
    sizes = vectors.element_sizes(dtype=torch.int64)
    widths = sizes[:, axis]
    after = sizes[:, list(ragged[ragged.index(axis) + 1 :])].prod(1)
    output_counts = sizes[:, list(axes)].prod(1)
    input_offsets = vectors.packed_offsets(dtype=torch.int64)
    zero = output_counts.new_zeros(1)
    output_offsets = torch.cat((zero, output_counts.cumsum(0)))
    metadata = torch.stack(
        (input_offsets, output_offsets, torch.cat((widths, zero)), torch.cat((after, zero))),
        dim=1,
    )
    if forward_mode_active(values) or (not is_compiling() and functorch_transforms_active()):
        output = _ragged_norm_native(values, metadata, eps)
    else:
        output = _forward(values, eps, metadata, bool(axes))
    batch_dim = 0 if vectors.batch_first else 1
    logical_axis = element_rank - int(element_rank == batch_dim)
    outer_size = list(vectors.shape)
    if keepdim:
        outer_size[logical_axis] = 1
        output_sizes = torch.cat((sizes[:, :-1], torch.ones_like(sizes[:, -1:])), 1)
        output = output.unsqueeze(-1)
        output_order = (*axes, *static, axis)
    else:
        del outer_size[logical_axis]
        output_sizes = sizes[:, :-1]
        output_order = (*axes, *static)
    return NestedTensor.from_packed(
        output,
        output_offsets,
        output_sizes,
        permutation=output_order,
        ragged_dims=axes,
        batch_first=vectors.batch_first,
        padding_value=vectors.padding_value,
        mask_value=vectors.mask_value,
        outer_size=tuple(outer_size),
        ragged_offsets=_hierarchical_offsets(sizes, axes),
        validate=False,
        materialize_python_metadata=False,
        mark_dynamic=False,
    )


def _ragged_norm_native(vectors: Tensor, geometry: Tensor, eps: float) -> Tensor:
    layout = geometry.tolist()
    tail = vectors.shape[1:]
    pieces = []
    for row, next_row in zip(layout[:-1], layout[1:], strict=True):
        source, target, width, inner = row
        out_count = next_row[1] - target
        if not out_count:
            continue
        before = out_count // inner
        source_count = next_row[0] - source
        sample_shape = (before, width, inner, *tail)
        source_values = vectors.narrow(0, source, source_count).reshape(sample_shape)
        pieces.append(dense._smoothed_vector_norm_native(source_values, eps, axis=1).flatten(0, 1))
    if not pieces:
        return vectors.narrow(0, 0, 0)
    return torch.cat(pieces, dim=0)


@torch.library.custom_op("oops::_smoothed_vector_norm_ragged_forward", mutates_args=())
def _forward(vectors: Tensor, eps: float, geometry: Tensor, ragged_output: bool) -> Tensor:
    return _run(vectors, geometry, eps)


def _cpu_norm(
    vectors: Tensor,
    geometry: Tensor,
    eps: float,
    result: Tensor,
    upstream: Tensor | None,
) -> None:
    layout = geometry.tolist()
    tail = vectors.shape[1:]
    for row, next_row in zip(layout[:-1], layout[1:], strict=True):
        source, target, width, inner = row
        out_count = next_row[1] - target
        if not out_count:
            continue
        before = out_count // inner
        source_count = next_row[0] - source
        sample_shape = (before, width, inner, *tail)
        source_values = vectors.narrow(0, source, source_count).view(sample_shape).movedim(1, -1)
        if upstream is None:
            norms = dense._run_forward(source_values, eps)
            result.narrow(0, target, out_count).copy_(norms.flatten(0, 1))
        else:
            cotangent = upstream.narrow(0, target, out_count).unflatten(0, (before, inner))
            grad = dense._run_backward(source_values, cotangent, eps)
            result.narrow(0, source, source_count).view(sample_shape).copy_(grad.movedim(-1, 1))


def _run(
    vectors: Tensor,
    geometry: Tensor,
    eps: float,
    upstream: Tensor | None = None,
) -> Tensor:
    packed_rows = int(geometry[-1, 1])
    tail = vectors.shape[1:]
    shape = (packed_rows, *tail) if upstream is None else vectors.shape
    static_volume = prod(tail)
    rows = packed_rows * static_volume
    if not rows or (upstream is not None and vectors.numel() == 0):
        return empty_contiguous(shape, device=vectors.device, dtype=vectors.dtype)
    result = torch.empty(shape, device=vectors.device, dtype=vectors.dtype)
    if not vectors.is_cuda:
        _cpu_norm(vectors, geometry, eps, result, upstream)
    else:
        triton.ragged_norm(vectors, geometry, eps, result, upstream, rows, static_volume)
    return result


@_forward.register_fake
def _forward_fake(vectors: Tensor, eps: float, geometry: Tensor, ragged_output: bool) -> Tensor:
    packed_rows = torch.library.get_ctx().new_dynamic_size(min=0) if ragged_output else geometry.shape[0] - 1
    return torch.empty((packed_rows, *vectors.shape[1:]), device=vectors.device, dtype=vectors.dtype)


@torch.library.custom_op("oops::_smoothed_vector_norm_ragged_backward", mutates_args=())
def _backward(vectors: Tensor, upstream: Tensor, eps: float, geometry: Tensor) -> Tensor:
    return _run(vectors, geometry, eps, upstream)


@_backward.register_fake
def _backward_fake(vectors: Tensor, upstream: Tensor, eps: float, geometry: Tensor) -> Tensor:
    return empty_contiguous(vectors.shape, device=vectors.device, dtype=vectors.dtype)


def _setup_context(ctx, inputs, output):
    vectors, ctx.eps, geometry, _ = inputs
    ctx.save_for_backward(vectors, geometry)


def _autograd_backward(ctx, gradient):
    vectors, geometry = ctx.saved_tensors
    if torch.is_grad_enabled() or forward_mode_active(gradient):
        with native_autograd():
            leaf = vectors.detach().requires_grad_() if not vectors.requires_grad else vectors.view_as(vectors)
            output = _ragged_norm_native(leaf, geometry, ctx.eps)
            if not output.requires_grad:
                return torch.zeros_like(vectors), None, None, None
            (grad_vectors,) = torch.autograd.grad(
                output,
                leaf,
                gradient,
                create_graph=torch.is_grad_enabled(),
                allow_unused=True,
                materialize_grads=True,
            )
        return grad_vectors, None, None, None
    return _backward(vectors, gradient, ctx.eps, geometry), None, None, None


torch.library.register_autograd(_forward, _autograd_backward, setup_context=_setup_context)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in ("_smoothed_vector_norm_ragged_forward", "_smoothed_vector_norm_ragged_backward"):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)
