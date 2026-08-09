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
from torch._prims_common import make_contiguous_strides_for
from torch.autograd import forward_ad
from torch.fx.experimental.symbolic_shapes import has_free_unbacked_symbols, statically_known_true

from oops.runtime import (
    HALF_DTYPES,
    STANDARD_FLOAT_DTYPES,
    broadcast_shapes,
    has_forward_mode_tangent,
    is_compiling,
    needs_grad,
    unsupported,
)


def _check_assignment_primals(operator: str, atom: Tensor, mask: Tensor | None) -> None:
    if has_forward_mode_tangent(atom, mask):
        raise unsupported(operator, "does not support forward-mode tangents on atom or atom_mask")


def _autocast_half_dtype(device_type: str) -> torch.dtype | None:
    if device_type not in ("cuda", "cpu") or not torch.is_autocast_enabled(device_type):
        return None
    dtype = torch.get_autocast_dtype(device_type)
    return dtype if dtype in HALF_DTYPES else None


def _prepare_assignment_autocast(device_type: str, *operands: Tensor | None) -> tuple[Tensor | None, ...]:
    target = _autocast_half_dtype(device_type)
    if target is None:
        return operands
    if any(operand is not None and (operand.dtype is torch.float64 or operand.is_complex()) for operand in operands):
        return operands
    return tuple(
        (
            operand.to(target)
            if operand is not None and operand.dtype in STANDARD_FLOAT_DTYPES and operand.dtype != target
            else operand
        )
        for operand in operands
    )


def _assignment_dtype(
    features: Tensor,
    weights: Tensor,
    mask: Tensor | None = None,
    *,
    normalize: bool = False,
) -> torch.dtype:
    dtype = features.dtype
    for coefficient in (weights, mask):
        if coefficient is None:
            continue
        if coefficient.is_floating_point() and coefficient.dtype != dtype:
            work = torch.float64 if torch.float64 in (dtype, coefficient.dtype) else torch.float32
            dtype = torch.promote_types(dtype, work) if dtype.is_complex else work
    if dtype in HALF_DTYPES:
        strided = features.layout == weights.layout == torch.strided and (mask is None or mask.layout == torch.strided)
        valid_weights = weights.is_floating_point() or weights.dtype is torch.bool
        valid_mask = mask is None or mask.is_floating_point() or mask.dtype is torch.bool
        fp16_sum_masked = not normalize and dtype is torch.float16 and mask is not None and mask.is_floating_point()
        # Integer casts and unnormalized FP16 masked products can lose range before contraction.
        if not (strided and valid_weights and valid_mask) or fp16_sum_masked:
            dtype = torch.float32
    return dtype


def _narrow_empty_assignment(
    atom: Tensor, weights: Tensor, mask: Tensor | None
) -> tuple[Tensor, Tensor, Tensor | None]:
    operands = (atom, weights, mask)
    if any(value is not None and value.layout != torch.strided for value in operands):
        return operands
    live = torch.sym_min(atom.numel(), 1) * torch.sym_min(weights.numel(), 1)
    if mask is not None:
        live *= torch.sym_min(mask.numel(), 1)
    if statically_known_true(live == 1):
        return operands
    # An empty contraction needs no coefficient casts, including a shared singleton mask.
    atom = _narrow_assignment(atom, -2, live)
    weights = _narrow_assignment(weights, -2, live)
    if mask is not None and mask.ndim:
        mask = _narrow_assignment(mask, -1, live)
    return atom, weights, mask


def _assignment_directions(operands, directions):
    return tuple(
        (
            torch.zeros((), device=operand.device, dtype=operand.dtype).expand(operand.shape)
            if direction is None
            else direction
        )
        for operand, direction in zip(operands, directions, strict=True)
    )


def _contract_assignment(left: Tensor, right: Tensor, *, transpose_left: bool = False) -> Tensor:
    opaque = False
    if is_compiling():
        opaque = has_free_unbacked_symbols(left) or has_free_unbacked_symbols(right)
        if not opaque and forward_ad._current_level < 0 and needs_grad(left, right):
            # A data-dependent slice can have a backed width in Dynamo and an unbacked width in AOT.
            reduction = left.shape[-2 if transpose_left else -1]
            opaque = not (statically_known_true(reduction > 0) or statically_known_true(reduction == 0))
    if opaque:
        return _assignment_contract(left, right, transpose_left=transpose_left)
    return _assignment_matmul(left.mT if transpose_left else left, right)


def _assignment_matmul(matrix: Tensor, features: Tensor) -> Tensor:
    # Matmul can use a zero batch stride for globally shared operands. For partial
    # sharing, fold the sample axes into the feature columns to avoid packing repeated matrices.
    if matrix.layout == features.layout == torch.strided:
        rank = max(matrix.ndim, features.ndim)
        prefix = (1,) * (rank - matrix.ndim) + matrix.shape[:-2]
        batch = (1,) * (rank - features.ndim) + features.shape[:-2]
        if any(statically_known_true(size != 1) for size in prefix) and any(
            statically_known_true((m == 1) & (f != 1)) for m, f in zip(prefix, batch, strict=True)
        ):
            return torch.einsum("...ij,...jk->...ik", matrix, features)
    return matrix @ features


def _assignment_totals(
    atom: Tensor, weights: Tensor, mask: Tensor | None, *, transpose_left: bool = False
) -> tuple[Tensor, Tensor]:
    work_dtype = torch.float64 if atom.dtype == torch.float64 else torch.float32
    unit = torch.ones((*atom.shape[:-1], 1), device=atom.device, dtype=work_dtype)
    features = torch.cat((atom.to(work_dtype), unit), dim=-1)
    if mask is not None:
        features = features * mask.to(work_dtype).unsqueeze(-1)
    weights = weights.to(work_dtype)
    left = weights if transpose_left else weights.mT
    return features, _contract_assignment(left, features, transpose_left=transpose_left)


def _assignment_mean(totals: Tensor, offset: Tensor | float) -> Tensor:
    count = totals[..., -1:]
    divisor = torch.where(count > 0, count + offset, 1.0)
    return totals[..., :-1] / divisor


def _native_vjp(
    atom: Tensor,
    weights: Tensor,
    mask: Tensor,
    offset: Tensor,
    upstream: Tensor,
    needs: tuple[bool, bool, bool],
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    features, totals = _assignment_totals(atom, weights, mask)
    return _assignment_vjp(atom, weights, mask, offset, upstream, needs, features, totals)


def _assignment_vjp(
    atom: Tensor,
    weights: Tensor,
    mask: Tensor,
    offset: Tensor,
    upstream: Tensor,
    needs: tuple[bool, bool, bool],
    features: Tensor,
    totals: Tensor,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    values, count = totals[..., :-1], totals[..., -1:]
    positive = count > 0
    divisor = torch.where(positive, count + offset, 1.0)
    signal = upstream / divisor
    mass = -(signal * (values / divisor)).sum(dim=-1, keepdim=True)
    grad_totals = torch.cat((signal, torch.where(positive, mass, 0.0)), dim=-1)
    need_atom, need_weights, need_mask = needs
    dw = (
        _contract_assignment(features, grad_totals.transpose(-1, -2)).sum_to_size(weights.shape)
        if need_weights
        else None
    )
    dx = dm = None
    if need_atom or need_mask:
        projection = _contract_assignment(weights, grad_totals)
        grad_features = projection[..., :-1]
        if need_atom:
            dx = (grad_features * mask.unsqueeze(-1)).sum_to_size(atom.shape)
        if need_mask:
            dm = ((grad_features * atom).sum(dim=-1) + projection[..., -1]).sum_to_size(mask.shape)
    return dx, dw, dm


def _projected_weight_adjoint(features, signal, weight):
    prefix = signal.shape[:-2]
    features = features.expand(*prefix, *features.shape[-2:])
    rank = len(prefix)
    kept, shared, shape, replicas = _repeat_axes(prefix, weight.shape[:-2])
    reduction = features.shape[-1] * prod(replicas)
    order = (*kept, rank, *shared, rank + 1)
    left = features.permute(order).reshape(*shape, features.shape[-2], reduction)
    right = signal.permute(order).reshape(*shape, signal.shape[-2], reduction)
    return (left @ right.transpose(-1, -2)).reshape(weight.shape).contiguous()


def _shared_projection(matrix, operand):
    prefix = operand.shape[:-2]
    rank = len(prefix)
    kept, shared, shape, replicas = _repeat_axes(prefix, matrix.shape[:-2])
    order = (*kept, rank, *shared, rank + 1)
    left = matrix.reshape(*shape, *matrix.shape[-2:])
    right = operand.permute(order).reshape(*shape, operand.shape[-2], prod(replicas) * operand.shape[-1])
    projected = (left @ right).reshape(*shape, matrix.shape[-2], *replicas, operand.shape[-1])
    return projected.permute(tuple(order.index(i) for i in range(rank + 2)))


def _native_hvp(
    atom: Tensor,
    weights: Tensor,
    mask: Tensor,
    offset: Tensor,
    upstream: Tensor,
    atom_direction: Tensor,
    weight_direction: Tensor,
    mask_direction: Tensor,
    *,
    features: Tensor | None = None,
    totals: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    packed_state = features is not None
    mask_shape = mask.shape
    mask, mask_direction = mask.unsqueeze(-1), mask_direction.unsqueeze(-1)
    unit = torch.ones((*atom.shape[:-1], 1), device=atom.device, dtype=atom.dtype)
    basis = torch.cat((atom, unit), dim=-1)
    direction = torch.cat((atom_direction, torch.zeros_like(unit)), dim=-1)
    if features is None:
        features = basis * mask
    feature_change = direction * mask + basis * mask_direction

    transpose = weights.transpose(-1, -2)
    transpose_change = weight_direction.transpose(-1, -2)
    if totals is None:
        totals = _contract_assignment(transpose, features)
    totals_change = _contract_assignment(transpose_change, features) + _contract_assignment(transpose, feature_change)

    count = totals[..., -1:]
    active = count > 0
    divisor = torch.where(active, count + offset, 1.0)
    divisor_change = torch.where(active, totals_change[..., -1:], 0.0)
    relative_change = divisor_change / divisor
    output = totals[..., :-1] / divisor
    output_change = totals_change[..., :-1] / divisor - output * relative_change
    signal = upstream / divisor
    signal_change = -signal * relative_change
    center = torch.where(active, -(signal * output).sum(dim=-1, keepdim=True), 0.0)
    center_change = torch.where(
        active,
        -(signal_change * output + signal * output_change).sum(dim=-1, keepdim=True),
        0.0,
    )
    cotangent = torch.cat((signal, center), dim=-1)
    cotangent_change = torch.cat((signal_change, center_change), dim=-1)

    if packed_state:
        weight_grad = _projected_weight_adjoint(feature_change, cotangent, weights)
        weight_grad.add_(_projected_weight_adjoint(features, cotangent_change, weights))
    else:
        weight_grad = _contract_assignment(feature_change, cotangent.transpose(-1, -2))
        weight_grad = weight_grad + _contract_assignment(features, cotangent_change.transpose(-1, -2))
    projected = _contract_assignment(weights, cotangent)
    projection_change = _contract_assignment(weight_direction, cotangent)
    projection_change = projection_change + _contract_assignment(weights, cotangent_change)
    atom_grad = projection_change[..., :-1] * mask + projected[..., :-1] * mask_direction
    mask_grad = (projection_change * basis + projected * direction).sum(dim=-1)
    return (
        atom_grad.sum_to_size(atom.shape),
        weight_grad.sum_to_size(weights.shape),
        mask_grad.sum_to_size(mask_shape),
        output_change,
    )


@torch.library.custom_op(
    "oops::_atom_assignment_slice_gradient",
    mutates_args=(),
    schema="(Tensor gradient, SymInt[] shape, int dim, SymInt live) -> Tensor",
)
def _compact_slice_gradient(gradient: Tensor, shape: tuple[int, ...], dim: int, live: int) -> Tensor:
    if live:
        return gradient.clone(memory_format=torch.contiguous_format)
    return gradient.new_zeros(()).expand(shape)


@_compact_slice_gradient.register_fake
def _compact_slice_gradient_fake(gradient: Tensor, shape: tuple[int, ...], dim: int, live: int) -> Tensor:
    return gradient.new_empty_strided(shape, tuple(live * stride for stride in make_contiguous_strides_for(shape)))


def _setup_compact_slice_gradient(ctx, inputs, output):
    _, _, ctx.dim, ctx.live = inputs


def _compact_slice_gradient_backward(ctx, gradient):
    return _narrow_assignment(gradient, ctx.dim, ctx.live), None, None, None


_compact_slice_gradient.register_autograd(_compact_slice_gradient_backward, setup_context=_setup_compact_slice_gradient)


# Keep the view's JVP while AOT traces the shape-dependent adjoint.
@torch.compiler.allow_in_graph
class _AssignmentSlice(torch.autograd.Function):
    generate_vmap_rule = True

    @staticmethod
    def forward(operand, dim, live):
        return operand.narrow(dim, 0, live * operand.shape[dim])

    @staticmethod
    def setup_context(ctx, inputs, output):
        operand, ctx.dim, ctx.live = inputs
        ctx.shape = operand.shape
        ctx.set_materialize_grads(False)

    @staticmethod
    def backward(ctx, gradient):
        if gradient is None or statically_known_true(ctx.live == 1):
            return gradient, None, None
        if statically_known_true(ctx.live == 0):
            # The incoming cotangent is empty. Its sum retains the higher-order edge.
            return gradient.sum(dtype=gradient.dtype).expand(ctx.shape), None, None
        return _compact_slice_gradient(gradient, ctx.shape, ctx.dim, ctx.live), None, None

    @staticmethod
    def jvp(ctx, tangent, _dim, _live):
        if tangent is None:
            return None
        return tangent.narrow(ctx.dim, 0, ctx.live * ctx.shape[ctx.dim])


def _narrow_assignment(operand: Tensor, dim: int, live: int) -> Tensor:
    if needs_grad(operand):
        return _AssignmentSlice.apply(operand, dim, live)
    return operand.narrow(dim, 0, live * operand.shape[dim])


@torch.library.custom_op(
    "oops::_atom_assignment_contract",
    mutates_args=(),
    schema="(Tensor left, Tensor right, SymInt[]? shape=None, bool transpose_left=False) -> Tensor",
)
def _assignment_contract(
    left: Tensor, right: Tensor, shape: list[int] | None = None, transpose_left: bool = False
) -> Tensor:
    with torch.autocast(left.device.type, enabled=False):
        output = _assignment_matmul(left.mT if transpose_left else left, right)
        return (output if shape is None else output.sum_to_size(shape)).contiguous()


def _assignment_contract_shape(left: Tensor, right: Tensor, transpose_left: bool) -> tuple[int, ...]:
    symbolic = has_free_unbacked_symbols(left) or has_free_unbacked_symbols(right)
    prefix = broadcast_shapes(left.shape[:-2], right.shape[:-2], symbolic=symbolic)
    return (*prefix, left.shape[-1 if transpose_left else -2], right.shape[-1])


@_assignment_contract.register_fake
def _fake_assignment_contract(
    left: Tensor, right: Tensor, shape: list[int] | None = None, transpose_left: bool = False
) -> Tensor:
    return left.new_empty(_assignment_contract_shape(left, right, transpose_left) if shape is None else shape)


def _setup_assignment_context(ctx, inputs, output) -> None:
    left, right, ctx.shape, ctx.transpose_left = inputs
    ctx.save_for_backward(left, right)


def _assignment_backward(ctx, gradient: Tensor) -> tuple[Tensor | None, Tensor | None, None, None]:
    left, right = ctx.saved_tensors
    if ctx.shape is not None:
        gradient = gradient.expand(_assignment_contract_shape(left, right, ctx.transpose_left))
    # The owning operand's singleton dimensions are only known at execution.
    left_grad = right_grad = None
    if ctx.needs_input_grad[0]:
        if ctx.transpose_left:
            left_grad = _assignment_contract(right.conj(), gradient.mT, left.shape)
        else:
            left_grad = _assignment_contract(gradient, right.mH, left.shape)
    if ctx.needs_input_grad[1]:
        adjoint = left.conj() if ctx.transpose_left else left.mH
        right_grad = _assignment_contract(adjoint, gradient, right.shape)
    return left_grad, right_grad, None, None


_assignment_contract.register_autograd(_assignment_backward, setup_context=_setup_assignment_context)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in ("_atom_assignment_slice_gradient", "_atom_assignment_contract"):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)


def _repeat_axes(prefix, batch_shape):
    rank = len(prefix)
    owned = (1,) * (rank - len(batch_shape)) + tuple(batch_shape)
    shared = tuple(i for i in range(rank) if owned[i] == 1 and prefix[i] != 1)
    kept = tuple(i for i in range(rank) if i not in shared)
    return kept, shared, tuple(prefix[i] for i in kept), tuple(prefix[i] for i in shared)
