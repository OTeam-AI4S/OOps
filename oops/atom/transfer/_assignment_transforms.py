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
from torch.autograd import forward_ad
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import empty_with_dependencies, functorch_transforms_active

from ._assignment_mean import (
    _assignment_mean_backward,
    _assignment_mean_forward,
    _assignment_mean_hvp,
    _AttachDerivative,
    _autograd_backward,
    _setup_context,
)
from .assignment import _dispatch_contract, _dispatch_totals


def _assignment_mean_transform(
    atom: Tensor,
    weights: Tensor,
    mask: Tensor,
    offset: Tensor,
    work_dtype: torch.dtype,
    out_dtype: torch.dtype,
) -> Tensor:
    return _TransformMean.apply(atom, weights, mask, offset, work_dtype, out_dtype)[0]


def _compiled_assignment_mean_dual(
    atom: Tensor,
    weights: Tensor,
    mask: Tensor,
    offset: Tensor,
    work_dtype: torch.dtype,
    out_dtype: torch.dtype,
) -> Tensor:
    primal, direction = forward_ad.unpack_dual(weights)
    output, features, totals = _assignment_mean_forward(atom, primal, mask, offset, work_dtype, out_dtype)
    if direction is None:
        return output
    tangent = _weight_direction(atom, primal, mask, offset, direction, features, totals, output.shape, out_dtype)
    return forward_ad.make_dual(output, tangent)


def _batch_front(tensor: Tensor, dim: int | None) -> Tensor:
    return tensor.unsqueeze(0) if dim is None else tensor.movedim(dim, 0)


def _batch_operands(arguments, dims, ranks):
    fronts = tuple(_batch_front(tensor, dim) for tensor, dim in zip(arguments, dims, strict=True))
    prefix_rank = max(tensor.ndim - rank - 1 for tensor, rank in zip(fronts, ranks, strict=True))
    return tuple(
        tensor.reshape(tensor.shape[0], *((1,) * (prefix_rank + rank + 1 - tensor.ndim)), *tensor.shape[1:])
        for tensor, rank in zip(fronts, ranks, strict=True)
    )


@torch.library.register_vmap(_assignment_mean_backward)
def _batch_backward(info, in_dims, *arguments):
    return _batch_backward_impl(_assignment_mean_backward, info, in_dims, *arguments)


def _batch_backward_impl(
    operation,
    info,
    in_dims,
    upstream,
    atom,
    weights,
    mask,
    offset,
    features,
    totals,
    need_atom,
    need_weights,
    need_mask,
):
    operands = atom, weights, mask
    dims = in_dims[1:4]
    batched = tuple(
        tensor.expand(info.batch_size, *tensor.shape[1:]) for tensor in _batch_operands(operands, dims, (2, 2, 1))
    )

    def batch_tensor(tensor, argument):
        front = _batch_front(tensor, in_dims[argument])
        return front.expand(info.batch_size, *front.shape[1:])

    features, totals = batch_tensor(features, 5), batch_tensor(totals, 6)
    gradients = operation(
        batch_tensor(upstream, 0),
        *batched,
        offset,
        features,
        totals,
        need_atom,
        need_weights,
        need_mask,
    )
    shapes = tuple(_batch_front(tensor, dim).shape[1:] for tensor, dim in zip(operands, dims, strict=True))
    result = tuple(
        grad.reshape(info.batch_size, *shape) if grad is not None else None
        for grad, shape in zip(gradients, shapes, strict=True)
    )
    return result, tuple(0 if grad is not None else None for grad in result)


@torch.library.register_vmap(_assignment_mean_hvp)
def _batch_mean_hvp(info, in_dims, atom, weights, mask, offset, upstream, hx, hw, hm, features, totals):
    operands = atom, weights, mask, upstream, hx, hw, hm
    dims = (*in_dims[:3], *in_dims[4:8])
    fronts = _batch_operands(operands, dims, (2, 2, 1, 2, 2, 2, 1))
    x, w, m, g, ax, aw, am = (value.expand(info.batch_size, *value.shape[1:]) for value in fronts)

    def batch_tensor(tensor, argument):
        front = _batch_front(tensor, in_dims[argument])
        return front.expand(info.batch_size, *front.shape[1:])

    features, totals = batch_tensor(features, 8), batch_tensor(totals, 9)
    gradients = _assignment_mean_hvp(x, w, m, offset, g, ax, aw, am, features, totals)
    shapes = tuple(_batch_front(value, dim).shape[1:] for value, dim in zip(operands[:4], dims[:4], strict=True))
    return tuple(grad.reshape(info.batch_size, *shape) for grad, shape in zip(gradients, shapes, strict=True)), (0,) * 4


def _native_direction(
    features: Tensor,
    totals: Tensor,
    offset: Tensor,
    direction: Tensor,
    out_dtype: torch.dtype,
) -> Tensor:
    work_dtype = totals.dtype
    count = totals[..., -1:]
    positive = count > 0
    divisor = torch.where(positive, count + offset.to(work_dtype), 1.0)
    change = _dispatch_contract(direction, features, transpose_left=True, work_dtype=work_dtype, out_dtype=work_dtype)
    count_change = torch.where(positive, change[..., -1:], 0.0)
    return ((change[..., :-1] - (totals[..., :-1] / divisor) * count_change) / divisor).to(out_dtype)


class _TransformMean(torch.autograd.Function):
    @staticmethod
    def forward(
        atom: Tensor,
        weights: Tensor,
        mask: Tensor,
        offset: Tensor,
        work_dtype: torch.dtype,
        out_dtype: torch.dtype,
    ):
        return _assignment_mean_forward(atom, weights, mask, offset, work_dtype, out_dtype)

    @staticmethod
    def setup_context(ctx, inputs, output):
        _setup_context(ctx, inputs, output)
        ctx.save_for_forward(*inputs[:4], output[1], output[2])
        ctx.output_shape = output[0].shape
        ctx.out_dtype = inputs[5]

    backward = staticmethod(_autograd_backward)

    @staticmethod
    def jvp(ctx, _atom_tangent, direction, _mask_tangent, _offset_tangent, _work_t, _out_t):
        if direction is None:
            return (None,) * 3
        atom, weights, mask, offset, features, totals = ctx.saved_tensors
        result = _weight_direction(
            atom, weights, mask, offset, direction, features, totals, ctx.output_shape, ctx.out_dtype
        )
        return result, None, None

    @staticmethod
    def vmap(info, in_dims, atom, weights, mask, offset, work_dtype, out_dtype):
        a, w, m = _batch_operands((atom, weights, mask), in_dims[:3], (2, 2, 1))
        output, features, totals = _TransformMean.apply(a, w, m, offset, work_dtype, out_dtype)
        features = features.expand(info.batch_size, *features.shape[1:])
        return (output, features, totals), (0, 0, 0)


def _weight_direction(atom, weights, mask, offset, direction, features, totals, output_shape, out_dtype):
    if statically_known_true((prod(output_shape) == 0) | (atom.shape[-2] == 0)):
        zero = empty_with_dependencies(
            torch.zeros((), device=atom.device, dtype=out_dtype), atom, weights, mask, direction
        )
        return zero.expand(output_shape)
    needs_derivative = torch.is_grad_enabled() and (
        functorch_transforms_active() or any(tensor.requires_grad for tensor in (atom, weights, mask, direction))
    )
    with torch.no_grad():
        native = _native_direction(features, totals, offset, direction, out_dtype)
    if needs_derivative:
        derivative = _native_direction(
            *_dispatch_totals(atom, weights, mask, work_dtype=totals.dtype), offset, direction, out_dtype
        )
        return _AttachDerivative.apply(native, derivative)
    return native
