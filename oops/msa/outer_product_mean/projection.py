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

from oops.runtime import (
    cuda_device_context,
    native_matmul_fp16_accumulation_enabled,
    restore_compact_gradients,
    triton_dot_precision,
)
from oops.runtime.weight_gradient import dense_weight_gradient

from .epilogue import (
    _accumulate_projection_gradient,
    _require_native_matmul_state,
)
from .layout import MSA_PROJECTION_WORKSPACE_BYTES, _compact_batch_adjoint, _projection_row_indices
from .triton import (
    triton_msa_dual_projection,
    triton_msa_projection_normalization,
    triton_msa_projection_normalization_backward,
    triton_strided_bmm,
)
from .triton.generic import _msa_projection_normalization_plan
from .triton.schedule import DualProjectionPlan

_MSA_DUAL_PROJECTION_SCHEMA = (
    "(Tensor msa, Tensor norm_weight, Tensor norm_bias, Tensor left_weight, Tensor right_weight, "
    "Tensor? left_bias, Tensor? right_bias, float eps, str input_precision, "
    "int native_matmul_state, bool packed, SymInt? live=None) -> (Tensor, Tensor)"
)


def _msa_dual_projection_forward_impl(
    msa: Tensor,
    norm_weight: Tensor,
    norm_bias: Tensor,
    left_weight: Tensor,
    right_weight: Tensor,
    left_bias: Tensor | None,
    right_bias: Tensor | None,
    eps: float,
    input_precision: str,
    native_matmul_state: int,
    plan: DualProjectionPlan | None = None,
    *,
    packed: bool = False,
) -> tuple[Tensor, Tensor]:
    _require_native_matmul_state(native_matmul_state)
    hidden = left_weight.shape[0]
    if hidden == 0:
        left = left_weight.new_empty((*msa.shape[:-1], hidden))
        return left, torch.empty_like(left)
    return triton_msa_dual_projection(
        msa,
        norm_weight,
        norm_bias,
        left_weight,
        right_weight,
        left_bias,
        right_bias,
        eps,
        input_precision,
        plan=plan,
        packed=packed,
    )


@torch.library.custom_op(
    "oops::_msa_dual_projection_active_forward",
    mutates_args=(),
    device_types="cuda",
    schema=_MSA_DUAL_PROJECTION_SCHEMA,
)
def _msa_dual_projection_forward(
    msa: Tensor,
    norm_weight: Tensor,
    norm_bias: Tensor,
    left_weight: Tensor,
    right_weight: Tensor,
    left_bias: Tensor | None,
    right_bias: Tensor | None,
    eps: float,
    input_precision: str,
    native_matmul_state: int,
    packed: bool,
    live: int | None = None,
) -> tuple[Tensor, Tensor]:
    if live == 0:
        _require_native_matmul_state(native_matmul_state)
        left = left_weight.new_empty((*msa.shape[:-1], 0))
        return left, torch.empty_like(left)
    left, right = _msa_dual_projection_forward_impl(
        msa,
        norm_weight,
        norm_bias,
        left_weight,
        right_weight,
        left_bias,
        right_bias,
        eps,
        input_precision,
        native_matmul_state,
        packed=packed,
    )
    if packed:
        hidden = left_weight.shape[0]
        rows = prod(msa.shape[:-1])
        return left.reshape(rows, hidden), right.reshape(rows, hidden)
    return left, right


@torch.library.register_fake(_msa_dual_projection_forward)
def _msa_dual_projection_forward_fake(
    msa: Tensor,
    norm_weight: Tensor,
    norm_bias: Tensor,
    left_weight: Tensor,
    right_weight: Tensor,
    left_bias: Tensor | None,
    right_bias: Tensor | None,
    eps: float,
    input_precision: str,
    native_matmul_state: int,
    packed: bool,
    live: int | None = None,
) -> tuple[Tensor, Tensor]:
    del (
        norm_weight,
        norm_bias,
        right_weight,
        left_bias,
        right_bias,
        eps,
        input_precision,
        native_matmul_state,
    )
    leading = (prod(msa.shape[:-1]),) if packed else msa.shape[:-1]
    hidden = left_weight.shape[0] if live is None else left_weight.shape[0] * live
    left = torch.empty((*leading, hidden), device=msa.device, dtype=left_weight.dtype)
    return left, torch.empty_like(left)


def _msa_dual_projection_forward_setup_context(
    ctx,
    inputs: tuple,
    output: tuple[Tensor, Tensor],
) -> None:
    (
        msa,
        norm_weight,
        norm_bias,
        left_weight,
        right_weight,
        left_bias,
        right_bias,
        eps,
        _precision,
        native_matmul_state,
        _packed,
        *_,
    ) = inputs
    need_msa, need_norm_weight, need_norm_bias, need_left, need_right, need_left_bias, need_right_bias = (
        ctx.needs_input_grad[:7]
    )
    need_normalized = need_msa or need_norm_weight or need_norm_bias
    if not (need_normalized or need_left or need_left_bias):
        ctx.mark_non_differentiable(output[0])
    if not (need_normalized or need_right or need_right_bias):
        ctx.mark_non_differentiable(output[1])
    ctx.save_for_backward(msa, norm_weight, norm_bias, left_weight, right_weight, left_bias, right_bias)
    ctx.eps = eps
    ctx.native_matmul_state = native_matmul_state
    ctx.live = inputs[11] if len(inputs) > 11 else None


def _msa_dual_projection_forward_autograd_backward(
    ctx,
    upstream_left: Tensor,
    upstream_right: Tensor,
    *,
    eager: bool = False,
) -> tuple[Tensor | None, ...]:
    msa, norm_weight, norm_bias, left_weight, right_weight, left_bias, right_bias = ctx.saved_tensors
    backward = (
        _msa_dual_projection_backward_impl if eager and not torch.is_grad_enabled() else _msa_dual_projection_backward
    )
    needs: tuple[bool, bool, bool, bool, bool, bool, bool] = ctx.needs_input_grad[:7]
    args = (
        upstream_left,
        upstream_right,
        msa,
        norm_weight,
        norm_bias,
        left_weight,
        right_weight,
        left_bias,
        right_bias,
        ctx.eps,
        ctx.native_matmul_state,
        *needs,
    )
    if ctx.live is not None:
        grad_msa, *parameter_grads = _msa_dual_projection_backward(*args, ctx.live)
        operands = norm_weight, norm_bias, left_weight, right_weight, left_bias, right_bias
        grads = grad_msa, *restore_compact_gradients(parameter_grads, operands, ctx.live)
    else:
        grads = backward(*args)
    return (*grads, *((None,) * (len(ctx.needs_input_grad) - len(grads))))


torch.library.register_autograd(
    _msa_dual_projection_forward,
    _msa_dual_projection_forward_autograd_backward,
    setup_context=_msa_dual_projection_forward_setup_context,
)


class _EagerMSADualProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *inputs):
        output = _msa_dual_projection_forward_impl(*inputs)
        _msa_dual_projection_forward_setup_context(ctx, (*inputs[:-1], False), output)
        return output

    @staticmethod
    def backward(ctx, upstream_left, upstream_right):
        return _msa_dual_projection_forward_autograd_backward(ctx, upstream_left, upstream_right, eager=True)


def _packed_msa_dual_projection(
    msa_rows: Tensor,
    norm_weight: Tensor,
    norm_bias: Tensor,
    left_weight: Tensor,
    right_weight: Tensor,
    left_bias: Tensor | None,
    right_bias: Tensor | None,
    eps: float,
    input_precision: str,
    native_matmul_state: int,
) -> tuple[Tensor, Tensor]:
    dense_view = msa_rows.movedim(0, -2)
    return _msa_dual_projection_forward(
        dense_view,
        norm_weight,
        norm_bias,
        left_weight,
        right_weight,
        left_bias,
        right_bias,
        eps,
        input_precision,
        native_matmul_state,
        True,
    )


_MSA_DUAL_PROJECTION_BACKWARD_SCHEMA = (
    "(Tensor upstream_left, Tensor upstream_right, Tensor msa, Tensor norm_weight, Tensor norm_bias, "
    "Tensor left_weight, Tensor right_weight, Tensor? left_bias, Tensor? right_bias, float eps, "
    "int native_matmul_state, bool need_msa, bool need_norm_weight, bool need_norm_bias, "
    "bool need_left_weight, bool need_right_weight, bool need_left_bias, bool need_right_bias, "
    "SymInt? live=None) "
    "-> (Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?)"
)


def _msa_dual_projection_backward_impl(
    upstream_left: Tensor,
    upstream_right: Tensor,
    msa: Tensor,
    norm_weight: Tensor,
    norm_bias: Tensor,
    left_weight: Tensor,
    right_weight: Tensor,
    left_bias: Tensor | None,
    right_bias: Tensor | None,
    eps: float,
    native_matmul_state: int,
    need_msa: bool,
    need_norm_weight: bool,
    need_norm_bias: bool,
    need_left_weight: bool,
    need_right_weight: bool,
    need_left_bias: bool,
    need_right_bias: bool,
) -> tuple[
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
]:
    with cuda_device_context(msa.device):
        _require_native_matmul_state(native_matmul_state)
        compute_dtype = torch.promote_types(msa.dtype, torch.float32)
        channels = msa.shape[-1]
        hidden = left_weight.shape[0]
        need_affine_grad = need_msa or need_norm_weight or need_norm_bias
        need_projection_input = need_left_weight or need_right_weight

        grad_norm_weight = grad_norm_bias = grad_left_weight = grad_right_weight = grad_left_bias = grad_right_bias = (
            None
        )
        if not any(
            (
                need_msa,
                need_norm_weight,
                need_norm_bias,
                need_left_weight,
                need_right_weight,
                need_left_bias,
                need_right_bias,
            )
        ):
            return (None,) * 7

        rows = prod(msa.shape[:-1])
        if rows == 0 or channels == 0 or hidden == 0:
            if need_left_bias and left_bias is not None:
                grad_left_bias = upstream_left.sum(tuple(range(upstream_left.ndim - 1)), dtype=compute_dtype).to(
                    left_bias.dtype
                )
            if need_right_bias and right_bias is not None:
                grad_right_bias = upstream_right.sum(tuple(range(upstream_right.ndim - 1)), dtype=compute_dtype).to(
                    right_bias.dtype
                )
            return (
                msa.new_zeros(msa.shape) if need_msa else None,
                torch.zeros_like(norm_weight) if need_norm_weight else None,
                torch.zeros_like(norm_bias) if need_norm_bias else None,
                torch.zeros_like(left_weight) if need_left_weight else None,
                torch.zeros_like(right_weight) if need_right_weight else None,
                grad_left_bias,
                grad_right_bias,
            )
        projection_dtype = left_weight.dtype
        dot_precision = triton_dot_precision(projection_dtype, None, native_matmul_state)
        fp16_acc = projection_dtype is torch.float16 and native_matmul_fp16_accumulation_enabled(native_matmul_state)
        channel_buffers = 5 + int(not msa.is_contiguous())
        row_bytes = (channel_buffers * channels + 3 * hidden + 4) * compute_dtype.itemsize
        row_bytes += msa.dim() * torch.int64.itemsize
        chunk_rows = max(1, MSA_PROJECTION_WORKSPACE_BYTES // row_bytes)
        grad_msa = torch.empty(msa.shape, device=msa.device, dtype=msa.dtype) if need_msa else None
        grad_msa_rows = None if grad_msa is None else grad_msa.reshape(-1, channels)
        row_indices: tuple[Tensor, ...] | None = None

        def row_chunk(value: Tensor, start: int, stop: int) -> Tensor:
            nonlocal row_indices
            if value.is_contiguous() or value.ndim == 2:
                return value.view(-1, value.shape[-1])[start:stop]
            if row_indices is None:
                row_indices = _projection_row_indices(tuple(msa.shape[:-1]), start, stop, msa.device)
            return value[row_indices]

        def backward_chunk(start: int, stop: int) -> None:
            nonlocal grad_norm_weight, grad_norm_bias, grad_left_weight, grad_right_weight
            nonlocal grad_left_bias, grad_right_bias
            upstream_left_rows = row_chunk(upstream_left, start, stop)
            upstream_right_rows = row_chunk(upstream_right, start, stop)
            mean = rstd = None
            msa_chunk = row_chunk(msa, start, stop)
            norm_plan = _msa_projection_normalization_plan(stop - start, channels)
            if need_projection_input:
                projection_input, mean, rstd = triton_msa_projection_normalization(
                    msa_chunk,
                    norm_weight,
                    norm_bias,
                    eps,
                    projection_dtype,
                    norm_plan,
                    save_stats=need_affine_grad,
                )
                if need_left_weight:
                    grad_left_weight = dense_weight_gradient(
                        upstream_left_rows,
                        projection_input,
                        accumulator=grad_left_weight,
                        output_dtype=compute_dtype,
                        dot_dtype=projection_dtype,
                        input_precision=dot_precision,
                        fp16_acc=fp16_acc,
                    )
                if need_right_weight:
                    grad_right_weight = dense_weight_gradient(
                        upstream_right_rows,
                        projection_input,
                        accumulator=grad_right_weight,
                        output_dtype=compute_dtype,
                        dot_dtype=projection_dtype,
                        input_precision=dot_precision,
                        fp16_acc=fp16_acc,
                    )
                del projection_input
            if need_left_bias:
                grad_left_bias = _accumulate_projection_gradient(
                    grad_left_bias, upstream_left_rows.sum(dim=0, dtype=compute_dtype)
                )
            if need_right_bias:
                grad_right_bias = _accumulate_projection_gradient(
                    grad_right_bias, upstream_right_rows.sum(dim=0, dtype=compute_dtype)
                )
            if need_affine_grad:
                input_gradient = None if grad_msa_rows is None else grad_msa_rows[start:stop]
                if input_gradient is not None and input_gradient.dtype == compute_dtype:
                    grad_affine = input_gradient
                    triton_strided_bmm(
                        upstream_left_rows,
                        left_weight,
                        out=grad_affine,
                        dot_dtype=projection_dtype,
                        precision=dot_precision,
                        fp16_acc=fp16_acc,
                    )
                else:
                    grad_affine = triton_strided_bmm(
                        upstream_left_rows,
                        left_weight,
                        out_dtype=compute_dtype,
                        dot_dtype=projection_dtype,
                        precision=dot_precision,
                        fp16_acc=fp16_acc,
                    )
                triton_strided_bmm(
                    upstream_right_rows,
                    right_weight,
                    out=grad_affine,
                    dot_dtype=projection_dtype,
                    precision=dot_precision,
                    fp16_acc=fp16_acc,
                    accumulate=True,
                )
                weight_gradient, bias_gradient = triton_msa_projection_normalization_backward(
                    grad_affine,
                    msa_chunk,
                    norm_weight,
                    eps,
                    mean,
                    rstd,
                    input_gradient,
                    need_norm_weight,
                    need_norm_bias,
                    norm_plan,
                )
                if weight_gradient is not None:
                    grad_norm_weight = _accumulate_projection_gradient(grad_norm_weight, weight_gradient)
                if bias_gradient is not None:
                    grad_norm_bias = _accumulate_projection_gradient(grad_norm_bias, bias_gradient)

        for start in range(0, rows, chunk_rows):
            row_indices = None
            backward_chunk(start, min(start + chunk_rows, rows))
        return (
            grad_msa,
            None if grad_norm_weight is None else grad_norm_weight.to(norm_weight.dtype),
            None if grad_norm_bias is None else grad_norm_bias.to(norm_bias.dtype),
            None if grad_left_weight is None else grad_left_weight.to(left_weight.dtype),
            None if grad_right_weight is None else grad_right_weight.to(right_weight.dtype),
            None if grad_left_bias is None or left_bias is None else grad_left_bias.to(left_bias.dtype),
            None if grad_right_bias is None or right_bias is None else grad_right_bias.to(right_bias.dtype),
        )


@torch.library.custom_op(
    "oops::_msa_dual_projection_active_backward",
    mutates_args=(),
    device_types="cuda",
    schema=_MSA_DUAL_PROJECTION_BACKWARD_SCHEMA,
)
def _msa_dual_projection_backward(
    upstream_left: Tensor,
    upstream_right: Tensor,
    msa: Tensor,
    norm_weight: Tensor,
    norm_bias: Tensor,
    left_weight: Tensor,
    right_weight: Tensor,
    left_bias: Tensor | None,
    right_bias: Tensor | None,
    eps: float,
    native_matmul_state: int,
    need_msa: bool,
    need_norm_weight: bool,
    need_norm_bias: bool,
    need_left_weight: bool,
    need_right_weight: bool,
    need_left_bias: bool,
    need_right_bias: bool,
    live: int | None = None,
) -> tuple[Tensor | None, ...]:
    if live == 0:
        _require_native_matmul_state(native_matmul_state)
        parameters = norm_weight, norm_bias, left_weight, right_weight, left_bias, right_bias
        needed = need_norm_weight, need_norm_bias, need_left_weight, need_right_weight, need_left_bias, need_right_bias
        return (
            msa.new_zeros(msa.shape) if need_msa else None,
            *(
                _compact_batch_adjoint(value, need, 0, fake=False)
                for value, need in zip(parameters, needed, strict=True)
            ),
        )
    return _msa_dual_projection_backward_impl(
        upstream_left,
        upstream_right,
        msa,
        norm_weight,
        norm_bias,
        left_weight,
        right_weight,
        left_bias,
        right_bias,
        eps,
        native_matmul_state,
        need_msa,
        need_norm_weight,
        need_norm_bias,
        need_left_weight,
        need_right_weight,
        need_left_bias,
        need_right_bias,
    )


@torch.library.register_fake(_msa_dual_projection_backward)
def _dual_projection_backward_fake(
    upstream_left: Tensor,
    upstream_right: Tensor,
    msa: Tensor,
    norm_weight: Tensor,
    norm_bias: Tensor,
    left_weight: Tensor,
    right_weight: Tensor,
    left_bias: Tensor | None,
    right_bias: Tensor | None,
    eps: float,
    native_matmul_state: int,
    need_msa: bool,
    need_norm_weight: bool,
    need_norm_bias: bool,
    need_left_weight: bool,
    need_right_weight: bool,
    need_left_bias: bool,
    need_right_bias: bool,
    live: int | None = None,
) -> tuple[Tensor | None, ...]:
    del upstream_left, upstream_right, eps, native_matmul_state
    if live is not None:
        parameters = norm_weight, norm_bias, left_weight, right_weight, left_bias, right_bias
        needed = need_norm_weight, need_norm_bias, need_left_weight, need_right_weight, need_left_bias, need_right_bias
        return (
            torch.empty(msa.shape, device=msa.device, dtype=msa.dtype) if need_msa else None,
            *(
                _compact_batch_adjoint(value, need, live, fake=True)
                for value, need in zip(parameters, needed, strict=True)
            ),
        )
    return (
        torch.empty(msa.shape, device=msa.device, dtype=msa.dtype) if need_msa else None,
        torch.empty_like(norm_weight) if need_norm_weight else None,
        torch.empty_like(norm_bias) if need_norm_bias else None,
        torch.empty_like(left_weight) if need_left_weight else None,
        torch.empty_like(right_weight) if need_right_weight else None,
        torch.empty_like(left_bias) if need_left_bias and left_bias is not None else None,
        torch.empty_like(right_bias) if need_right_bias and right_bias is not None else None,
    )


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in (
    "_msa_dual_projection_active_forward",
    "_msa_dual_projection_active_backward",
):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)
