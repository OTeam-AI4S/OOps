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

from . import native
from ._assignment_replay import _register_assignment_mean_replay
from .assignment import _assignment_directions, _native_hvp
from .triton import (
    _assignment_mean_metadata,
    _run_assignment_mean_backward,
    _run_assignment_mean_forward,
)


def _assignment_mean(
    atom: Tensor,
    weights: Tensor,
    mask: Tensor | None,
    offset: float,
    *,
    work_dtype: torch.dtype | None = None,
    out_dtype: torch.dtype | None = None,
) -> Tensor:
    resolved_work = (
        (torch.float64 if atom.dtype is torch.float64 else torch.float32) if work_dtype is None else work_dtype
    )
    resolved_out = atom.dtype if out_dtype is None else out_dtype
    if mask is None:
        # The implicit mask must keep its scalar backing on an empty domain.
        shape = compact_shape(atom.shape[:-1], torch.sym_min(atom.numel(), 1))
        mask = torch.ones((), device=atom.device, dtype=resolved_work).expand(shape)
    if mask.dim() == 0:
        mask = mask.unsqueeze(0)
    compiling = is_compiling()
    if compiling:
        epsilon = torch.zeros((), device=atom.device, dtype=resolved_work) + offset
    else:
        epsilon = torch.full((), offset, device=atom.device, dtype=resolved_work)
    if not compiling and (functorch_transforms_active() or has_forward_mode_tangent(weights)):
        from ._assignment_transforms import _assignment_mean_transform

        return _assignment_mean_transform(atom, weights, mask, epsilon, resolved_work, resolved_out)
    if compiling and forward_ad._current_level >= 0:
        from ._assignment_transforms import _compiled_assignment_mean_dual

        return _compiled_assignment_mean_dual(atom, weights, mask, epsilon, resolved_work, resolved_out)
    if plain_tensor_call(atom, weights, mask):
        if needs_grad(atom, weights, mask):
            return _AssignmentMean.apply(atom, weights, mask, epsilon, resolved_work, resolved_out)
        return _prepare_forward(atom, weights, mask, epsilon, resolved_work, resolved_out)[0]
    return _assignment_mean_forward(atom, weights, mask, epsilon, resolved_work, resolved_out)[0]


def _prepare_forward(
    atom: Tensor,
    weights: Tensor,
    mask: Tensor,
    offset: Tensor,
    work_dtype: torch.dtype,
    out_dtype: torch.dtype,
) -> tuple[Tensor, Tensor, Tensor]:
    if atom.is_cuda:
        return _run_assignment_mean_forward(atom, weights, mask, offset, work_dtype, out_dtype)
    if not (atom.numel() and weights.numel() and mask.numel()):
        output, features, totals = _assignment_mean_metadata(
            atom, weights, mask, work_dtype=work_dtype, out_dtype=out_dtype
        )
        return output.zero_(), features, totals
    features, totals = native._cpu_assignment_totals(atom.to(work_dtype), weights.to(work_dtype), mask.to(work_dtype))
    out = native._cpu_mean_from_totals(totals, offset.to(work_dtype)).to(out_dtype)
    return out.contiguous(), features.contiguous(), totals.contiguous()


_FORWARD_SCHEMA = (
    "(Tensor atom, Tensor weights, Tensor mask, Tensor offset, ScalarType work_dtype, ScalarType out_dtype) "
    "-> (Tensor, Tensor, Tensor)"
)


@torch.library.custom_op(
    "oops::_assignment_mean_forward", mutates_args=(), device_types=("cpu", "cuda"), schema=_FORWARD_SCHEMA
)
def _assignment_mean_forward(
    atom: Tensor,
    weights: Tensor,
    mask: Tensor,
    offset: Tensor,
    work_dtype: torch.dtype,
    out_dtype: torch.dtype,
) -> tuple[Tensor, Tensor, Tensor]:
    return _prepare_forward(atom, weights, mask, offset, work_dtype, out_dtype)


@_assignment_mean_forward.register_fake
def _fake_forward(
    atom: Tensor,
    weights: Tensor,
    mask: Tensor,
    offset: Tensor,
    work_dtype: torch.dtype,
    out_dtype: torch.dtype,
):
    del offset
    symbolic = any(has_free_unbacked_symbols(value) for value in (atom, weights, mask))
    return _assignment_mean_metadata(atom, weights, mask, work_dtype=work_dtype, out_dtype=out_dtype, symbolic=symbolic)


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
        return _run_assignment_mean_backward(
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
        work_dtype = totals.dtype
        gradients = native._cpu_assignment_vjp(
            atom.to(work_dtype),
            weights.to(work_dtype),
            mask.to(work_dtype),
            offset.to(work_dtype),
            upstream.to(work_dtype),
            needs,
            features,
            totals,
        )
        grad_atom, grad_weights, grad_mask = (
            value.to(operand.dtype).contiguous() if value is not None else None
            for value, operand in zip(gradients, operands, strict=True)
        )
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
    del upstream, offset, features, totals
    return tuple(
        operand.new_empty(operand.shape) if needed else None
        for operand, needed in zip((atom, weights, mask), (need_atom, need_weights, need_mask), strict=True)
    )


class _AttachDerivative(torch.autograd.Function):
    generate_vmap_rule = True

    @staticmethod
    def forward(value: Tensor, derivative_source: Tensor) -> Tensor:
        del derivative_source
        return value

    @staticmethod
    def setup_context(ctx, inputs, output):
        del ctx, inputs, output

    @staticmethod
    def backward(ctx, upstream: Tensor) -> tuple[None, Tensor]:
        del ctx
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
        return (
            torch.zeros_like(atom, memory_format=torch.contiguous_format),
            torch.zeros_like(weights, memory_format=torch.contiguous_format),
            torch.zeros_like(mask, memory_format=torch.contiguous_format),
            torch.zeros_like(upstream, memory_format=torch.contiguous_format),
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
    del offset, atom_direction, weight_direction, mask_direction, features, totals
    return tuple(value.new_empty(value.shape) for value in (atom, weights, mask, upstream))


def _setup_higher_order(ctx, inputs, output):
    del output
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
    ctx.save_for_backward(*inputs[:4], *output[1:])


def _finish_backward(ctx, upstream, backward):
    atom, weights, mask = ctx.saved_tensors[:3]
    needs = tuple(
        bool(need and operand.is_floating_point())
        for need, operand in zip(ctx.needs_input_grad[:3], (atom, weights, mask), strict=True)
    )
    if not any(needs):
        return None, None, None, None, None, None
    differentiable = torch.is_grad_enabled()
    if differentiable:
        if statically_known_true((atom.shape[-2] == 0) | (upstream.numel() == 0)):
            zero = empty_with_dependencies(
                torch.zeros((), device=atom.device, dtype=upstream.dtype), atom, weights, mask, upstream
            )
            gradients = tuple(
                zero.to(operand.dtype).expand(operand.shape) if need else None
                for operand, need in zip((atom, weights, mask), needs, strict=True)
            )
            return (*gradients, None, None, None)
        return (*_AssignmentMeanAdjoint.apply(upstream, *ctx.saved_tensors, *needs), None, None, None)
    return (*backward(upstream, *ctx.saved_tensors, *needs), None, None, None)


def _autograd_backward(ctx, upstream, *_):
    if upstream is None:
        return None, None, None, None, None, None
    return _finish_backward(ctx, upstream, _assignment_mean_backward)


class _AssignmentMean(torch.autograd.Function):
    @staticmethod
    def forward(ctx, atom, weights, mask, offset, work_dtype, out_dtype):
        value, *state = _prepare_forward(atom, weights, mask, offset, work_dtype, out_dtype)
        ctx.save_for_backward(atom, weights, mask, offset, *state)
        return value

    @staticmethod
    def backward(ctx, upstream):
        return _finish_backward(ctx, upstream, _prepare_backward)


torch.library.register_autograd(_assignment_mean_forward, _autograd_backward, setup_context=_setup_context)
