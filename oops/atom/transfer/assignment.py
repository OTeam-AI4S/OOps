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
from torch._prims_common import make_contiguous_strides_for
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    HALF_DTYPES,
    STANDARD_FLOAT_DTYPES,
    has_forward_mode_tangent,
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


def _dispatch_contract(
    left: Tensor,
    right: Tensor,
    *,
    transpose_left: bool = False,
    transpose_right: bool = False,
    target_shape: tuple[int, ...] | None = None,
    work_dtype: torch.dtype | None = None,
    out_dtype: torch.dtype | None = None,
) -> Tensor:
    if left.is_cuda:
        from .triton import triton_assignment_contract

        return triton_assignment_contract(
            left,
            right,
            transpose_left=transpose_left,
            transpose_right=transpose_right,
            target_batch=None if target_shape is None else target_shape[:-2],
            work_dtype=work_dtype,
            out_dtype=out_dtype,
        )
    from . import native

    resolved_work = torch.promote_types(left.dtype, right.dtype) if work_dtype is None else work_dtype
    if not resolved_work.is_floating_point:
        resolved_work = torch.float32
    resolved_out = resolved_work if out_dtype is None else out_dtype
    return native._cpu_contract_assignment(
        left.to(resolved_work),
        right.to(resolved_work),
        transpose_left=transpose_left,
        transpose_right=transpose_right,
        target_shape=target_shape,
    ).to(resolved_out)


def _dispatch_totals(
    atom: Tensor,
    weights: Tensor,
    mask: Tensor | None,
    *,
    work_dtype: torch.dtype | None = None,
) -> tuple[Tensor, Tensor]:
    resolved_work = (
        (torch.float64 if atom.dtype is torch.float64 else torch.float32) if work_dtype is None else work_dtype
    )
    unit = torch.ones((*atom.shape[:-1], 1), device=atom.device, dtype=resolved_work)
    features = torch.cat((atom.to(resolved_work), unit), dim=-1)
    if mask is not None:
        features = features * mask.to(resolved_work).unsqueeze(-1)
    totals = _dispatch_contract(
        weights,
        features,
        transpose_left=True,
        work_dtype=resolved_work,
        out_dtype=resolved_work,
    )
    return features, totals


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
    if totals is not None:
        work_dtype = totals.dtype
    elif any(t.dtype is torch.float64 for t in (atom, weights, mask, upstream)):
        work_dtype = torch.float64
    else:
        work_dtype = torch.float32

    mask_shape = mask.shape
    atom_w = atom.to(work_dtype)
    weights_w = weights.to(work_dtype)
    mask_u = mask.to(work_dtype).unsqueeze(-1)
    offset_w = offset.to(work_dtype)
    up_w = upstream.to(work_dtype)
    ax_w = atom_direction.to(work_dtype)
    aw_w = weight_direction.to(work_dtype)
    am_u = mask_direction.to(work_dtype).unsqueeze(-1)

    unit = torch.ones((*atom_w.shape[:-1], 1), device=atom.device, dtype=work_dtype)
    basis = torch.cat((atom_w, unit), dim=-1)
    direction = torch.cat((ax_w, torch.zeros_like(unit)), dim=-1)
    features_w = basis * mask_u if features is None else features.to(work_dtype)
    feature_change = direction * mask_u + basis * am_u

    totals_w = (
        _dispatch_contract(weights_w, features_w, transpose_left=True, work_dtype=work_dtype, out_dtype=work_dtype)
        if totals is None
        else totals.to(work_dtype)
    )
    totals_change = _dispatch_contract(
        aw_w, features_w, transpose_left=True, work_dtype=work_dtype, out_dtype=work_dtype
    ) + _dispatch_contract(weights_w, feature_change, transpose_left=True, work_dtype=work_dtype, out_dtype=work_dtype)

    count = totals_w[..., -1:]
    active = count > 0
    divisor = torch.where(active, count + offset_w, 1.0)
    divisor_change = torch.where(active, totals_change[..., -1:], 0.0)
    relative_change = divisor_change / divisor
    output = totals_w[..., :-1] / divisor
    output_change = totals_change[..., :-1] / divisor - output * relative_change
    signal = up_w / divisor
    signal_change = -signal * relative_change
    center = torch.where(active, -(signal * output).sum(dim=-1, keepdim=True), 0.0)
    center_change = torch.where(
        active,
        -(signal_change * output + signal * output_change).sum(dim=-1, keepdim=True),
        0.0,
    )
    cotangent = torch.cat((signal, center), dim=-1)
    cotangent_change = torch.cat((signal_change, center_change), dim=-1)

    weight_grad = _dispatch_contract(
        feature_change,
        cotangent,
        transpose_right=True,
        target_shape=tuple(weights.shape),
        work_dtype=work_dtype,
        out_dtype=work_dtype,
    ) + _dispatch_contract(
        features_w,
        cotangent_change,
        transpose_right=True,
        target_shape=tuple(weights.shape),
        work_dtype=work_dtype,
        out_dtype=work_dtype,
    )
    projected = _dispatch_contract(weights_w, cotangent, work_dtype=work_dtype, out_dtype=work_dtype)
    projection_change = _dispatch_contract(
        aw_w, cotangent, work_dtype=work_dtype, out_dtype=work_dtype
    ) + _dispatch_contract(weights_w, cotangent_change, work_dtype=work_dtype, out_dtype=work_dtype)
    atom_grad = projection_change[..., :-1] * mask_u + projected[..., :-1] * am_u
    mask_grad = (projection_change * basis + projected * direction).sum(dim=-1)
    return (
        atom_grad.sum_to_size(atom.shape).to(atom.dtype),
        weight_grad.to(weights.dtype),
        mask_grad.sum_to_size(mask_shape).to(mask.dtype),
        output_change.to(upstream.dtype),
    )


@torch.library.custom_op(
    "oops::_atom_assignment_slice_gradient",
    mutates_args=(),
    schema="(Tensor gradient, SymInt[] shape, int dim, SymInt live) -> Tensor",
)
def _compact_slice_gradient(gradient: Tensor, shape: tuple[int, ...], dim: int, live: int) -> Tensor:
    del dim
    if live:
        return gradient.clone(memory_format=torch.contiguous_format)
    return gradient.new_zeros(()).expand(shape)


@_compact_slice_gradient.register_fake
def _compact_slice_gradient_fake(gradient: Tensor, shape: tuple[int, ...], dim: int, live: int) -> Tensor:
    del dim
    return gradient.new_empty_strided(shape, tuple(live * stride for stride in make_contiguous_strides_for(shape)))


def _setup_compact_slice_gradient(ctx, inputs, output):
    del output
    _, _, ctx.dim, ctx.live = inputs


def _compact_slice_gradient_backward(ctx, upstream):
    return _narrow_assignment(upstream, ctx.dim, ctx.live), None, None, None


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
        del output
        operand, ctx.dim, ctx.live = inputs
        ctx.shape = operand.shape
        ctx.set_materialize_grads(False)

    @staticmethod
    def backward(ctx, upstream):
        if upstream is None or statically_known_true(ctx.live == 1):
            return upstream, None, None
        if statically_known_true(ctx.live == 0):
            # The incoming cotangent is empty. Its sum retains the higher-order edge.
            return upstream.sum(dtype=upstream.dtype).expand(ctx.shape), None, None
        return _compact_slice_gradient(upstream, ctx.shape, ctx.dim, ctx.live), None, None

    @staticmethod
    def jvp(ctx, tangent, _dim, _live):
        if tangent is None:
            return None
        return tangent.narrow(ctx.dim, 0, ctx.live * ctx.shape[ctx.dim])


def _narrow_assignment(operand: Tensor, dim: int, live: int) -> Tensor:
    if needs_grad(operand):
        return _AssignmentSlice.apply(operand, dim, live)
    return operand.narrow(dim, 0, live * operand.shape[dim])


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
_NEGATIVE_DISPATCH.impl("_atom_assignment_slice_gradient", torch.library.fallthrough_kernel)
