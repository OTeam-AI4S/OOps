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
from torch.autograd import forward_ad
from torch.fx.experimental.symbolic_shapes import has_free_unbacked_symbols, statically_known_true

from oops.runtime import (
    compact_shape,
    empty_with_dependencies,
    functorch_transforms_active,
    has_forward_mode_tangent,
    is_compiling,
    needs_grad,
    plain_tensor_call,
)

from ._assignment_replay import _register_assignment_mean_replay
from .assignment import _assignment_directions
from .assignment import _assignment_mean as _mean_from_totals
from .assignment import _assignment_totals, _assignment_vjp, _native_hvp
from .triton.assignment_mean import assignment_mean_backward as cuda_backward
from .triton.assignment_mean import assignment_mean_forward as cuda_forward
from .triton.assignment_mean import assignment_mean_metadata as cuda_metadata


def _assignment_mean(atom: Tensor, weights: Tensor, mask: Tensor | None, offset: float) -> Tensor:
    if mask is None:
        # The implicit mask must keep its scalar backing on an empty domain.
        shape = compact_shape(atom.shape[:-1], torch.sym_min(atom.numel(), 1))
        mask = torch.ones((), device=atom.device, dtype=atom.dtype).expand(shape)
    if mask.dim() == 0:
        mask = mask.unsqueeze(0)
    compiling = is_compiling()
    if compiling:
        epsilon = torch.zeros((), device=atom.device, dtype=atom.dtype) + offset
    else:
        epsilon = torch.full((), offset, device=atom.device, dtype=atom.dtype)
    if not compiling and (functorch_transforms_active() or has_forward_mode_tangent(weights)):
        from ._assignment_transforms import _assignment_mean_transform

        return _assignment_mean_transform(atom, weights, mask, epsilon)
    if compiling and forward_ad._current_level >= 0:
        from ._assignment_transforms import _compiled_assignment_mean_dual

        return _compiled_assignment_mean_dual(atom, weights, mask, epsilon)
    if plain_tensor_call(atom, weights, mask):
        if needs_grad(atom, weights, mask):
            return _AssignmentMean.apply(atom, weights, mask, epsilon)
        return _prepare_forward(atom, weights, mask, epsilon)[0]
    return _assignment_mean_forward(atom, weights, mask, epsilon)[0]


def _prepare_forward(atom: Tensor, weights: Tensor, mask: Tensor, offset: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    if atom.is_cuda:
        return cuda_forward(atom, weights, mask, offset)
    if not (atom.numel() and weights.numel() and mask.numel()):
        output, features, totals = cuda_metadata(atom, weights, mask)
        return output.zero_(), features, totals
    features, totals = _assignment_totals(atom, weights, mask)
    return _mean_from_totals(totals, offset).contiguous(), features.contiguous(), totals.contiguous()


@torch.library.custom_op("oops::_assignment_mean_forward", mutates_args=(), device_types=("cpu", "cuda"))
def _assignment_mean_forward(
    atom: Tensor, weights: Tensor, mask: Tensor, offset: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    return _prepare_forward(atom, weights, mask, offset)


@_assignment_mean_forward.register_fake
def _fake_forward(atom: Tensor, weights: Tensor, mask: Tensor, offset: Tensor):
    symbolic = any(has_free_unbacked_symbols(value) for value in (atom, weights, mask))
    return cuda_metadata(atom, weights, mask, symbolic=symbolic)


_BACKWARD_SCHEMA = (
    "(Tensor upstream, Tensor atom, Tensor weights, Tensor mask, Tensor offset, Tensor features, Tensor totals, "
    "bool need_atom, bool need_weights, bool need_mask) "
    "-> (Tensor?, Tensor?, Tensor?)"
)


def _prepare_backward(
    upstream: Tensor,
    atom: Tensor,
    weights: Tensor,
    mask: Tensor,
    offset: Tensor,
    features: Tensor,
    totals: Tensor,
    need_atom: bool,
    need_weights: bool,
    need_mask: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    if atom.is_cuda:
        return cuda_backward(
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
        )
    operands = atom, weights, mask
    needs = need_atom, need_weights, need_mask
    if not (atom.shape[-2] and upstream.numel()):
        grad_atom, grad_weights, grad_mask = (
            torch.zeros_like(value, memory_format=torch.contiguous_format) if need else None
            for value, need in zip(operands, needs, strict=True)
        )
    else:
        gradients = _assignment_vjp(*operands, offset, upstream, needs, features, totals)
        grad_atom, grad_weights, grad_mask = (value.contiguous() if value is not None else None for value in gradients)
    return grad_atom, grad_weights, grad_mask


@torch.library.custom_op(
    "oops::_assignment_mean_backward", mutates_args=(), device_types=("cpu", "cuda"), schema=_BACKWARD_SCHEMA
)
def _assignment_mean_backward(
    upstream: Tensor,
    atom: Tensor,
    weights: Tensor,
    mask: Tensor,
    offset: Tensor,
    features: Tensor,
    totals: Tensor,
    need_atom: bool,
    need_weights: bool,
    need_mask: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    return _prepare_backward(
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
    )


@_assignment_mean_backward.register_fake
def _fake_backward(upstream, atom, weights, mask, offset, features, totals, need_atom, need_weights, need_mask):
    return tuple(
        operand.new_empty(operand.shape) if needed else None
        for operand, needed in zip((atom, weights, mask), (need_atom, need_weights, need_mask), strict=True)
    )


class _AttachDerivative(torch.autograd.Function):
    generate_vmap_rule = True

    @staticmethod
    def forward(value: Tensor, derivative_source: Tensor) -> Tensor:
        return value

    @staticmethod
    def setup_context(ctx, inputs, output):
        pass

    @staticmethod
    def backward(ctx, upstream: Tensor) -> tuple[None, Tensor]:
        return None, upstream


@torch.library.custom_op("oops::_assignment_mean_hvp", mutates_args=(), device_types=("cpu", "cuda"))
def _assignment_mean_hvp(
    atom: Tensor,
    weights: Tensor,
    mask: Tensor,
    offset: Tensor,
    upstream: Tensor,
    atom_direction: Tensor,
    weight_direction: Tensor,
    mask_direction: Tensor,
    features: Tensor,
    totals: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if not upstream.numel() or not atom.shape[-2]:
        return tuple(
            torch.zeros_like(value, memory_format=torch.contiguous_format) for value in (atom, weights, mask, upstream)
        )
    arguments = atom, weights, mask, offset, upstream, atom_direction, weight_direction, mask_direction
    dx, dw, dm, dg = _native_hvp(*arguments, features=features, totals=totals)
    return dx.contiguous(), dw.contiguous(), dm.contiguous(), dg.contiguous()


@_assignment_mean_hvp.register_fake
def _fake_hvp(
    atom,
    weights,
    mask,
    offset,
    upstream,
    atom_direction,
    weight_direction,
    mask_direction,
    features,
    totals,
):
    return tuple(value.new_empty(value.shape) for value in (atom, weights, mask, upstream))


def _setup_higher_order(ctx, inputs, output):
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(*inputs[:7])


def _assignment_mean_native_hvp(atom, weights, mask, offset, upstream, directions, state):
    complete = _assignment_directions((atom, weights, mask), directions)
    return _assignment_mean_hvp(atom, weights, mask, offset, upstream, *complete, *state)


_replay_assignment_mean_adjoint = _register_assignment_mean_replay(_assignment_mean_native_hvp)


def _assignment_mean_higher_order(ctx, atom_direction, weight_direction, mask_direction):
    upstream, atom, weights, mask, offset, *state = ctx.saved_tensors
    directions = atom_direction, weight_direction, mask_direction
    need_upstream, need_atom, need_weights, need_mask = ctx.needs_input_grad[:4]
    if not statically_known_true((atom.shape[-2] > 0) & (upstream.numel() > 0)):
        dx, dw, dm, dg = _replay_assignment_mean_adjoint(
            (atom, weights, mask, upstream),
            offset,
            state,
            directions,
            (need_atom, need_weights, need_mask, need_upstream),
        )
        return (dg, dx, dw, dm, *(None,) * 6)
    complete = _assignment_directions((atom, weights, mask), directions)
    arguments = atom, weights, mask, offset, upstream, *complete
    with torch.no_grad():
        gradients = _assignment_mean_hvp(*arguments, *state[:2])
    if torch.is_grad_enabled():
        gradients = tuple(
            _AttachDerivative.apply(value, derivative)
            for value, derivative in zip(gradients, _native_hvp(*arguments), strict=True)
        )
    dx, dw, dm, dg = gradients
    needed = ctx.needs_input_grad[:4]
    result = tuple(value if need else None for value, need in zip((dg, dx, dw, dm), needed, strict=True))
    return (*result, *(None,) * 6)


class _AssignmentMeanAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(*arguments):
        return _assignment_mean_backward(*arguments)

    setup_context = staticmethod(_setup_higher_order)
    backward = staticmethod(_assignment_mean_higher_order)

    @staticmethod
    def vmap(info, in_dims, *arguments):
        from ._assignment_transforms import _batch_backward_impl

        return _batch_backward_impl(_AssignmentMeanAdjoint.apply, info, in_dims, *arguments)


def _setup_context(ctx, inputs, output):
    ctx.mark_non_differentiable(*output[1:])
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(*inputs, *output[1:])


def _finish_backward(ctx, upstream, backward):
    needs = ctx.needs_input_grad[:3]
    differentiable = torch.is_grad_enabled()
    if differentiable:
        atom, weights, mask = ctx.saved_tensors[:3]
        if statically_known_true((atom.shape[-2] == 0) | (upstream.numel() == 0)):
            zero = empty_with_dependencies(
                torch.zeros((), device=atom.device, dtype=atom.dtype), atom, weights, mask, upstream
            )
            gradients = tuple(
                zero.expand(operand.shape) if need else None
                for operand, need in zip((atom, weights, mask), needs, strict=True)
            )
            return (*gradients, None)
        return (*_AssignmentMeanAdjoint.apply(upstream, *ctx.saved_tensors, *needs), None)
    return (*backward(upstream, *ctx.saved_tensors, *needs), None)


def _autograd_backward(ctx, upstream, *_):
    if upstream is None:
        return None, None, None, None
    return _finish_backward(ctx, upstream, _assignment_mean_backward)


class _AssignmentMean(torch.autograd.Function):
    @staticmethod
    def forward(ctx, atom, weights, mask, offset):
        value, *state = _prepare_forward(atom, weights, mask, offset)
        ctx.save_for_backward(atom, weights, mask, offset, *state)
        return value

    @staticmethod
    def backward(ctx, upstream):
        return _finish_backward(ctx, upstream, _prepare_backward)


torch.library.register_autograd(_assignment_mean_forward, _autograd_backward, setup_context=_setup_context)
