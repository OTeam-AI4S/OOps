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
from torch.fx.experimental.symbolic_shapes import has_free_unbacked_symbols, statically_known_true

from oops.runtime import (
    broadcast_shapes,
    empty_contiguous,
    forward_mode_active,
    functorch_transforms_active,
    is_compiling,
    needs_grad,
    plain_tensor_call,
    zeros_with_dependency,
)

from .. import native
from . import assignment_generic


@torch.library.custom_op(
    "oops::_assignment_contract_cuda",
    mutates_args=(),
    device_types="cuda",
    schema=(
        "(Tensor left, Tensor right, Tensor? scale, bool transpose_left, bool transpose_right, "
        "int scale_mode, SymInt[]? target_batch, ScalarType work_dtype, ScalarType out_dtype) -> Tensor"
    ),
)
def _assignment_contract_cuda(
    left: Tensor,
    right: Tensor,
    scale: Tensor | None,
    transpose_left: bool,
    transpose_right: bool,
    scale_mode: int,
    target_batch: list[int] | None,
    work_dtype: torch.dtype,
    out_dtype: torch.dtype,
) -> Tensor:
    return assignment_generic._run_assignment_contract(
        left,
        right,
        transpose_left=transpose_left,
        transpose_right=transpose_right,
        scale=scale,
        scale_mode=scale_mode,
        target_batch=None if target_batch is None else tuple(target_batch),
        work_dtype=work_dtype,
        out_dtype=out_dtype,
    )


@_assignment_contract_cuda.register_fake
def _assignment_contract_cuda_fake(
    left,
    right,
    scale,
    transpose_left,
    transpose_right,
    scale_mode,
    target_batch,
    work_dtype,
    out_dtype,
):
    del scale_mode, work_dtype
    m = left.shape[-1 if transpose_left else -2]
    n = right.shape[-2 if transpose_right else -1]
    if target_batch is not None:
        batch = tuple(target_batch)
    else:
        symbolic = (
            has_free_unbacked_symbols(left)
            or has_free_unbacked_symbols(right)
            or (scale is not None and has_free_unbacked_symbols(scale))
        )
        s_pref = () if scale is None or scale.ndim == 0 else scale.shape[:-1]
        batch = broadcast_shapes(left.shape[:-2], right.shape[:-2], s_pref, symbolic=symbolic)
    return empty_contiguous((*batch, m, n), device=left.device, dtype=out_dtype)


@torch.library.custom_op(
    "oops::_assignment_vjp_finish_cuda",
    mutates_args=(),
    device_types="cuda",
    schema=(
        "(Tensor packed, Tensor atom, Tensor mask, int extra_col, bool need_atom, bool need_mask) "
        "-> (Tensor?, Tensor?)"
    ),
)
def _assignment_vjp_finish_cuda(
    packed: Tensor,
    atom: Tensor,
    mask: Tensor,
    extra_col: int,
    need_atom: bool,
    need_mask: bool,
) -> tuple[Tensor | None, Tensor | None]:
    return assignment_generic._run_assignment_vjp_finish(
        packed,
        atom,
        mask,
        extra_col=extra_col,
        need_atom=need_atom,
        need_mask=need_mask,
    )


@_assignment_vjp_finish_cuda.register_fake
def _assignment_vjp_finish_cuda_fake(packed, atom, mask, extra_col, need_atom, need_mask):
    del packed, extra_col
    return (
        empty_contiguous(atom.shape, device=atom.device, dtype=atom.dtype) if need_atom else None,
        empty_contiguous(mask.shape, device=mask.device, dtype=mask.dtype) if need_mask else None,
    )


def _contract_setup_context(ctx, inputs, output):
    left, right, scale, transpose_left, transpose_right, scale_mode, target_batch, work_dtype, _out_dtype = inputs
    ctx.transpose_left = transpose_left
    ctx.transpose_right = transpose_right
    ctx.scale_mode = scale_mode
    ctx.has_scale = scale is not None and scale_mode != 0
    ctx.target_batch = target_batch
    ctx.work_dtype = work_dtype
    ctx.left_shape = left.shape
    ctx.right_shape = right.shape
    ctx.scale_shape = None if scale is None else scale.shape
    ctx.left_dtype = left.dtype
    ctx.right_dtype = right.dtype
    ctx.scale_dtype = None if scale is None else scale.dtype
    ctx.empty_out = statically_known_true(output.numel() == 0)
    if not ctx.empty_out:
        ctx.save_for_backward(left, right, scale)
    ctx.set_materialize_grads(False)


def _contract_backward(ctx, upstream: Tensor | None):
    if upstream is None:
        return (None,) * 9
    need_left = ctx.needs_input_grad[0] and ctx.left_dtype.is_floating_point
    need_right = ctx.needs_input_grad[1] and ctx.right_dtype.is_floating_point
    need_scale = (
        ctx.has_scale and ctx.needs_input_grad[2] and ctx.scale_dtype is not None and ctx.scale_dtype.is_floating_point
    )
    if not (need_left or need_right or need_scale):
        return (None,) * 9
    if ctx.empty_out:
        if torch.is_grad_enabled():
            d_left = (
                zeros_with_dependency(upstream, ctx.left_shape, compact=True).to(ctx.left_dtype) if need_left else None
            )
            d_right = (
                zeros_with_dependency(upstream, ctx.right_shape, compact=True).to(ctx.right_dtype)
                if need_right
                else None
            )
            d_scale = (
                zeros_with_dependency(upstream, ctx.scale_shape, compact=True).to(ctx.scale_dtype)
                if need_scale
                else None
            )
        else:
            d_left = (
                torch.zeros((), device=upstream.device, dtype=ctx.left_dtype).expand(ctx.left_shape)
                if need_left
                else None
            )
            d_right = (
                torch.zeros((), device=upstream.device, dtype=ctx.right_dtype).expand(ctx.right_shape)
                if need_right
                else None
            )
            d_scale = (
                torch.zeros((), device=upstream.device, dtype=ctx.scale_dtype).expand(ctx.scale_shape)
                if need_scale
                else None
            )
        return d_left, d_right, d_scale, None, None, None, None, None, None

    left, right, scale = ctx.saved_tensors
    d_left = d_right = d_scale = None
    if not ctx.has_scale:
        if need_left:
            if ctx.transpose_left:
                d_left = triton_assignment_contract(
                    right,
                    upstream,
                    transpose_left=ctx.transpose_right,
                    transpose_right=True,
                    target_batch=list(left.shape[:-2]),
                    work_dtype=ctx.work_dtype,
                    out_dtype=left.dtype,
                )
            else:
                d_left = triton_assignment_contract(
                    upstream,
                    right,
                    transpose_right=not ctx.transpose_right,
                    target_batch=list(left.shape[:-2]),
                    work_dtype=ctx.work_dtype,
                    out_dtype=left.dtype,
                )
        if need_right:
            if ctx.transpose_right:
                d_right = triton_assignment_contract(
                    upstream,
                    left,
                    transpose_left=True,
                    transpose_right=ctx.transpose_left,
                    target_batch=list(right.shape[:-2]),
                    work_dtype=ctx.work_dtype,
                    out_dtype=right.dtype,
                )
            else:
                d_right = triton_assignment_contract(
                    left,
                    upstream,
                    transpose_left=not ctx.transpose_left,
                    target_batch=list(right.shape[:-2]),
                    work_dtype=ctx.work_dtype,
                    out_dtype=right.dtype,
                )
        return d_left, d_right, None, None, None, None, None, None, None

    # Scaled contraction (used by masked atom_to_token_sum: transpose_left=True, transpose_right=False, scale_mode=2).
    assert scale is not None
    if torch.is_grad_enabled():
        d_left, d_right, d_scale = native._differentiable_scaled_contract_backward(
            upstream,
            left,
            right,
            scale,
            transpose_left=ctx.transpose_left,
            transpose_right=ctx.transpose_right,
            scale_mode=ctx.scale_mode,
            target_batch=ctx.target_batch,
            work_dtype=ctx.work_dtype,
            need_left=need_left,
            need_right=need_right,
            need_scale=need_scale,
        )
        return d_left, d_right, d_scale, None, None, None, None, None, None
    if need_left:
        d_left = triton_assignment_contract(
            right,
            upstream,
            transpose_right=True,
            scale=scale,
            scale_mode=1,
            target_batch=list(left.shape[:-2]),
            work_dtype=ctx.work_dtype,
            out_dtype=left.dtype,
        )
    if need_right and not need_scale:
        d_right = triton_assignment_contract(
            left,
            upstream,
            scale=scale,
            scale_mode=1,
            target_batch=list(right.shape[:-2]),
            work_dtype=ctx.work_dtype,
            out_dtype=right.dtype,
        )
    elif need_scale:
        proj = triton_assignment_contract(
            left,
            upstream,
            work_dtype=ctx.work_dtype,
            out_dtype=ctx.work_dtype,
        )
        finish_fn = (
            assignment_generic._run_assignment_vjp_finish
            if plain_tensor_call(proj, right, scale)
            else _assignment_vjp_finish_cuda
        )
        d_right, d_scale = finish_fn(proj, right, scale, 0, need_right, True)
    return d_left, d_right, d_scale, None, None, None, None, None, None


torch.library.register_autograd(
    _assignment_contract_cuda,
    _contract_backward,
    setup_context=_contract_setup_context,
)


def _vmap_assignment_contract_impl(
    operation,
    info,
    in_dims,
    left,
    right,
    scale,
    transpose_left,
    transpose_right,
    scale_mode,
    target_batch,
    work_dtype,
    out_dtype,
):
    l_dim, r_dim, s_dim = in_dims[:3]
    ranks = [left.ndim - (0 if l_dim is None else 1) - 2, right.ndim - (0 if r_dim is None else 1) - 2]
    if scale is not None:
        s_inner = scale.ndim - (0 if s_dim is None else 1)
        ranks.append(max(0, s_inner - 1))
    max_pref = max(ranks)

    def _align_front(tensor, dim, matrix_dims):
        front = tensor.unsqueeze(0) if dim is None else tensor.movedim(dim, 0)
        if matrix_dims == 1 and front.ndim == 1:
            # Scalar scale () -> (B, *(1,)*max_pref, 1)
            return front.reshape(front.shape[0], *(1,) * (max_pref + 1))
        inner_pref = front.ndim - 1 - matrix_dims
        return front.reshape(front.shape[0], *(1,) * (max_pref - inner_pref), *front.shape[1:])

    b_left = _align_front(left, l_dim, 2)
    b_right = _align_front(right, r_dim, 2)
    b_scale = None if scale is None else _align_front(scale, s_dim, 1)
    b_target = (
        None if target_batch is None else [info.batch_size, *(1,) * (max_pref - len(target_batch)), *target_batch]
    )

    out = operation(
        b_left,
        b_right,
        b_scale,
        transpose_left,
        transpose_right,
        scale_mode,
        b_target,
        work_dtype,
        out_dtype,
    )
    return out, 0


@torch.library.register_vmap(_assignment_contract_cuda)
def _vmap_assignment_contract(info, in_dims, *arguments):
    return _vmap_assignment_contract_impl(_assignment_contract_cuda, info, in_dims, *arguments)


class _AssignmentContractAD(torch.autograd.Function):
    @staticmethod
    def forward(left, right, scale, transpose_left, transpose_right, scale_mode, target_batch, work_dtype, out_dtype):
        return assignment_generic._run_assignment_contract(
            left,
            right,
            transpose_left=transpose_left,
            transpose_right=transpose_right,
            scale=scale,
            scale_mode=scale_mode,
            target_batch=None if target_batch is None else tuple(target_batch),
            work_dtype=work_dtype,
            out_dtype=out_dtype,
        )

    @staticmethod
    def setup_context(ctx, inputs, output):
        _contract_setup_context(ctx, inputs, output)
        left, right, scale, transpose_left, transpose_right, scale_mode, target_batch, work_dtype, out_dtype = inputs
        ctx.save_for_forward(left, right, scale)
        ctx.fwd_cfg = (transpose_left, transpose_right, scale_mode, target_batch, work_dtype, out_dtype)

    backward = staticmethod(_contract_backward)

    @staticmethod
    def jvp(ctx, d_left, d_right, d_scale, *_):
        left, right, scale = ctx.saved_tensors
        tl_flag, tr_flag, s_mode, t_batch, w_dtype, o_dtype = ctx.fwd_cfg
        tb = None if t_batch is None else tuple(t_batch)
        total = None
        if d_left is not None:
            total = assignment_generic._run_assignment_contract(
                d_left,
                right,
                transpose_left=tl_flag,
                transpose_right=tr_flag,
                scale=scale,
                scale_mode=s_mode,
                target_batch=tb,
                work_dtype=w_dtype,
                out_dtype=o_dtype,
            )
        if d_right is not None:
            term = assignment_generic._run_assignment_contract(
                left,
                d_right,
                transpose_left=tl_flag,
                transpose_right=tr_flag,
                scale=scale,
                scale_mode=s_mode,
                target_batch=tb,
                work_dtype=w_dtype,
                out_dtype=o_dtype,
            )
            total = term if total is None else total + term
        if d_scale is not None and s_mode != 0:
            term = assignment_generic._run_assignment_contract(
                left,
                right,
                transpose_left=tl_flag,
                transpose_right=tr_flag,
                scale=d_scale,
                scale_mode=s_mode,
                target_batch=tb,
                work_dtype=w_dtype,
                out_dtype=o_dtype,
            )
            total = term if total is None else total + term
        return total

    @staticmethod
    def vmap(info, in_dims, *arguments):
        return _vmap_assignment_contract_impl(_AssignmentContractAD.apply, info, in_dims, *arguments)


def triton_assignment_contract(
    left: Tensor,
    right: Tensor,
    *,
    transpose_left: bool = False,
    transpose_right: bool = False,
    scale: Tensor | None = None,
    scale_mode: int = 0,
    target_batch: list[int] | tuple[int, ...] | None = None,
    work_dtype: torch.dtype | None = None,
    out_dtype: torch.dtype | None = None,
) -> Tensor:
    resolved_work = torch.promote_types(left.dtype, right.dtype) if work_dtype is None else work_dtype
    if not resolved_work.is_floating_point:
        resolved_work = torch.float32
    resolved_out = resolved_work if out_dtype is None else out_dtype
    tb_list = None if target_batch is None else list(target_batch)

    if forward_mode_active(left, right, scale) or (not is_compiling() and functorch_transforms_active()):
        return _AssignmentContractAD.apply(
            left,
            right,
            scale,
            transpose_left,
            transpose_right,
            scale_mode,
            tb_list,
            resolved_work,
            resolved_out,
        )
    requires_grad = needs_grad(left, right, scale) or functorch_transforms_active()
    if plain_tensor_call(left, right, scale) and not requires_grad:
        return assignment_generic._run_assignment_contract(
            left,
            right,
            transpose_left=transpose_left,
            transpose_right=transpose_right,
            scale=scale,
            scale_mode=scale_mode,
            target_batch=None if tb_list is None else tuple(tb_list),
            work_dtype=resolved_work,
            out_dtype=resolved_out,
        )
    return _assignment_contract_cuda(
        left,
        right,
        scale,
        transpose_left,
        transpose_right,
        scale_mode,
        tb_list,
        resolved_work,
        resolved_out,
    )


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in (
    "_assignment_contract_cuda",
    "_assignment_vjp_finish_cuda",
):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)
