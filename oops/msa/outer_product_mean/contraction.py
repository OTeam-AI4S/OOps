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

from oops.runtime import (
    compact_shape,
    cuda_device_context,
    empty_contiguous,
    native_matmul_fp16_accumulation_enabled,
    resolve_neg_preserving_broadcast,
    restore_compact_gradients,
    restore_compact_view,
    triton_dot_precision,
)

from .epilogue import (
    _compact_pair_count,
    _require_native_matmul_state,
)
from .layout import _compact_batch_adjoint, _dense_output_live
from .plan import ContractionPlan, _direct_pair_chunk_shape, _resolve_contraction_plan
from .triton import (
    pair_backward_target_for,
    pair_tail_target,
    triton_dense_outer_chunk,
    triton_empty_outer_epilogue_channels,
    triton_outer_product_count_backward,
    triton_project_pair_outer_mean_backward_chunk,
    triton_project_pair_outer_mean_chunk,
    triton_project_pair_outer_numerator,
    triton_project_pair_outer_weight_backward,
    triton_strided_bmm,
)
from .triton.profiles import CONTRACTION_WORKSPACE_BYTES


def _direct_contraction_forward(
    left: Tensor,
    right: Tensor,
    plan: ContractionPlan,
    count: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    native_matmul_state: int,
    divide_before_projection: bool,
    denominator_eps: float,
    clamp_denominator: bool,
) -> Tensor:
    batch, _depth, tokens, _hidden = left.shape
    count = _compact_pair_count(count)
    channels = weight.shape[0]
    compute_dtype = weight.dtype
    output = torch.empty((batch, tokens, tokens, channels), device=left.device, dtype=compute_dtype)
    projection_target = pair_tail_target(left.device)
    outer_fp16_acc = left.dtype is torch.float16 and native_matmul_fp16_accumulation_enabled(native_matmul_state)
    for start in range(0, tokens, plan.pair_chunk):
        stop = min(start + plan.pair_chunk, tokens)
        for key_start in range(0, tokens, plan.key_chunk):
            key_stop = min(key_start + plan.key_chunk, tokens)
            outer_chunk = triton_dense_outer_chunk(
                left,
                right,
                start,
                stop,
                key_start,
                key_stop,
                plan.outer_precision,
                fp16_acc=outer_fp16_acc,
            )
            triton_project_pair_outer_mean_chunk(
                outer_chunk,
                count.squeeze(-1),
                weight,
                bias,
                output,
                chunk_start=start,
                key_start=key_start,
                input_precision=plan.projection_precision,
                divide_before_projection=divide_before_projection,
                denominator_eps=denominator_eps,
                clamp_denominator=clamp_denominator,
                target=projection_target,
            )
            del outer_chunk
    return output


def _accumulate_count_mask_gradient(
    mask: Tensor,
    gradient: Tensor,
    count_gradient: Tensor,
    queries: slice,
    keys: slice,
    count_precision: str,
) -> None:
    count_gradient = count_gradient.squeeze(-1)
    triton_strided_bmm(
        mask[:, :, keys],
        count_gradient.transpose(-2, -1),
        out=gradient[:, :, queries],
        dot_dtype=torch.float32,
        precision=count_precision,
        accumulate=True,
    )
    triton_strided_bmm(
        mask[:, :, queries],
        count_gradient,
        out=gradient[:, :, keys],
        dot_dtype=torch.float32,
        precision=count_precision,
        accumulate=True,
    )


def _count_mask_adjoint_live(upstream: Tensor, left: Tensor, mask: Tensor, divide_before: bool) -> int:
    live = torch.sym_min(upstream.numel(), 1) * torch.sym_min(mask.numel(), 1)
    # Post-projection division still evaluates a zero numerator at a singular denominator.
    return live * torch.sym_min(left.numel(), 1) if divide_before else live


def _compact_count_mask_adjoint(mask: Tensor | None, live: int, *, fake: bool) -> Tensor | None:
    if mask is None:
        return None
    shape = compact_shape(mask.shape, live)
    return mask.new_empty(shape) if fake else mask.new_zeros(shape)


def _empty_outer_count_mask_gradient(
    mask: Tensor,
    upstream: Tensor,
    count: Tensor,
    bias: Tensor | None,
    eps: float,
    clamp: bool,
    count_precision: str,
) -> Tensor:
    batch, tokens, _, channels = upstream.shape
    mask = resolve_neg_preserving_broadcast(mask)
    gradient = torch.zeros_like(mask, memory_format=torch.contiguous_format)
    query_chunk, key_chunk = _direct_pair_chunk_shape(
        tokens,
        CONTRACTION_WORKSPACE_BYTES,
        row_bytes=batch * tokens * ((channels + 1) * torch.float32.itemsize),
    )
    for start in range(0, tokens, query_chunk):
        queries = slice(start, start + query_chunk)
        for key in range(0, tokens, key_chunk):
            keys = slice(key, key + key_chunk)
            count_gradient = triton_outer_product_count_backward(
                upstream[:, queries, keys], None, count[:, queries, keys], bias, False, eps, clamp
            )
            _accumulate_count_mask_gradient(mask, gradient, count_gradient, queries, keys, count_precision)
    return gradient


def _direct_contraction_backward(
    upstream: Tensor,
    left: Tensor,
    right: Tensor,
    plan: ContractionPlan,
    count: Tensor,
    count_mask: Tensor | None,
    weight: Tensor,
    bias: Tensor | None,
    divide_before_projection: bool,
    denominator_eps: float,
    clamp_denominator: bool,
    need_left: bool,
    need_right: bool,
    need_weight: bool,
    need_bias: bool,
    native_matmul_state: int,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    batch, depth, tokens, hidden = left.shape
    # Saved-tensor hooks can restore projections with non-mergeable token and hidden strides.
    if need_right or need_weight or count_mask is not None:
        left = resolve_neg_preserving_broadcast(left.flatten(-2)).unflatten(-1, (tokens, hidden))
    if need_left or need_weight or count_mask is not None:
        right = resolve_neg_preserving_broadcast(right.flatten(-2)).unflatten(-1, (tokens, hidden))
    compute_dtype = weight.dtype
    weight_precision = triton_dot_precision(compute_dtype, None, native_matmul_state)
    count_precision = triton_dot_precision(torch.float32, None, native_matmul_state)
    outer_fp16_acc = left.dtype is torch.float16 and native_matmul_fp16_accumulation_enabled(native_matmul_state)
    grad_left = torch.empty_like(left) if need_left else None
    grad_right_acc = torch.empty(right.shape, device=right.device, dtype=torch.float32) if need_right else None
    grad_mask = None
    if count_mask is None:
        count = _compact_pair_count(count)
    else:
        count_mask = resolve_neg_preserving_broadcast(count_mask)
        grad_mask = torch.zeros_like(count_mask, memory_format=torch.contiguous_format)
    grad_weight_acc = torch.zeros_like(weight, dtype=torch.float32) if need_weight else None
    grad_bias_acc = torch.zeros_like(bias, dtype=torch.float32) if need_bias and bias is not None else None
    pair_backward_target = pair_backward_target_for(left.device) if need_left or need_right else None
    share_grad_projected = divide_before_projection and need_weight and (need_left or need_right)
    for start in range(0, tokens, plan.backward_chunk):
        stop = min(start + plan.backward_chunk, tokens)
        grad_left_acc = (
            torch.empty((batch, depth, stop - start, hidden), device=left.device, dtype=torch.float32)
            if need_left
            else None
        )
        for key_start in range(0, tokens, plan.backward_key_chunk):
            key_stop = min(key_start + plan.backward_key_chunk, tokens)
            chunk_grad = upstream[:, start:stop, key_start:key_stop]
            chunk_count = count if count.ndim < 2 else count[:, start:stop, key_start:key_stop]
            if divide_before_projection:
                # Triton clamps the raw count in each kernel. Share its layout across consumers.
                if share_grad_projected or grad_mask is not None:
                    chunk_count = chunk_count.resolve_neg().contiguous()
                scaled_grad_float = None
            else:
                denominator = chunk_count.float() + denominator_eps
                if clamp_denominator:
                    denominator = denominator.clamp_min(1)
                scaled_grad_float = chunk_grad / denominator
                del denominator
            grad_projected = chunk_grad if scaled_grad_float is None else scaled_grad_float.to(compute_dtype)
            outer_chunk = None
            if grad_bias_acc is not None:
                source = chunk_grad if scaled_grad_float is None else scaled_grad_float
                grad_bias_acc.add_(source.sum(dim=(0, 1, 2), dtype=torch.float32))
                del source
            del scaled_grad_float
            if need_weight or grad_mask is not None:
                outer_chunk = triton_dense_outer_chunk(
                    left,
                    right,
                    start,
                    stop,
                    key_start,
                    key_stop,
                    plan.outer_precision,
                    fp16_acc=outer_fp16_acc,
                )
            if grad_mask is not None:
                assert count_mask is not None
                assert outer_chunk is not None
                numerator = triton_project_pair_outer_numerator(
                    outer_chunk, weight, chunk_count if divide_before_projection else None, plan.projection_precision
                )
                count_grad = triton_outer_product_count_backward(
                    chunk_grad,
                    numerator,
                    chunk_count,
                    bias,
                    divide_before_projection,
                    denominator_eps,
                    clamp_denominator,
                )
                queries, keys = slice(start, stop), slice(key_start, key_stop)
                _accumulate_count_mask_gradient(count_mask, grad_mask, count_grad, queries, keys, count_precision)
                del count_grad, numerator
            if grad_weight_acc is not None:
                assert outer_chunk is not None
                if share_grad_projected:
                    grad_projected = grad_projected.contiguous().resolve_neg()
                contribution = triton_project_pair_outer_weight_backward(
                    outer_chunk, grad_projected, chunk_count if divide_before_projection else None, weight_precision
                )
                grad_weight_acc.add_(contribution)
                del contribution
            del outer_chunk
            if need_left or need_right:
                grad_pair = triton_project_pair_outer_mean_backward_chunk(
                    grad_projected,
                    weight,
                    chunk_count if divide_before_projection else None,
                    plan.projection_precision,
                    outer_dtype=left.dtype,
                    target=pair_backward_target,
                )
                if share_grad_projected:
                    # Release the shared copy before the activation matmuls.
                    grad_projected = chunk_grad
                pair_matrix = grad_pair.reshape(batch, (stop - start) * hidden, (key_stop - key_start) * hidden)
                if grad_left_acc is not None:
                    right_matrix = right[:, :, key_start:key_stop].reshape(
                        batch, depth, (key_stop - key_start) * hidden
                    )
                    triton_strided_bmm(
                        right_matrix,
                        pair_matrix.transpose(1, 2),
                        out=grad_left_acc.flatten(-2),
                        dot_dtype=left.dtype,
                        precision=plan.outer_precision,
                        fp16_acc=outer_fp16_acc,
                        accumulate=key_start != 0,
                    )
                    del right_matrix
                if grad_right_acc is not None:
                    left_matrix = left[:, :, start:stop].reshape(batch, depth, (stop - start) * hidden)
                    triton_strided_bmm(
                        left_matrix,
                        pair_matrix,
                        out=grad_right_acc[:, :, key_start:key_stop].flatten(-2),
                        dot_dtype=left.dtype,
                        precision=plan.outer_precision,
                        fp16_acc=outer_fp16_acc,
                        accumulate=start != 0,
                    )
                    del left_matrix
                del grad_pair, pair_matrix
            del chunk_grad, chunk_count, grad_projected
        if grad_left is not None:
            assert grad_left_acc is not None
            grad_left[:, :, start:stop].copy_(grad_left_acc)
        del grad_left_acc
    return (
        grad_left,
        None if grad_right_acc is None else grad_right_acc.to(right.dtype),
        grad_mask,
        None if grad_weight_acc is None else grad_weight_acc.to(weight.dtype),
        None if grad_bias_acc is None or bias is None else grad_bias_acc.to(bias.dtype),
    )


_MSA_CONTRACTION_SCHEMA = (
    "(Tensor left, Tensor right, Tensor count, Tensor? count_mask, Tensor weight, Tensor? bias, "
    "str outer_precision, str projection_precision, int native_matmul_state, "
    "bool divide_before_projection, float denominator_eps, bool clamp_denominator, "
    "SymInt[]? output_shape=None) -> Tensor"
)


def _execute_contraction_forward(
    left: Tensor,
    right: Tensor,
    count: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    plan: ContractionPlan,
    native_matmul_state: int,
    divide_before_projection: bool,
    denominator_eps: float,
    clamp_denominator: bool,
) -> Tensor:
    with cuda_device_context(left.device):
        return _direct_contraction_forward(
            left,
            right,
            plan,
            count,
            weight,
            bias,
            native_matmul_state,
            divide_before_projection,
            denominator_eps,
            clamp_denominator,
        )


def _msa_contraction_forward_impl(
    left: Tensor,
    right: Tensor,
    count: Tensor,
    count_mask: Tensor | None,
    weight: Tensor,
    bias: Tensor | None,
    outer_precision: str,
    projection_precision: str,
    native_matmul_state: int,
    divide_before_projection: bool,
    denominator_eps: float,
    clamp_denominator: bool,
    plan: ContractionPlan | None = None,
) -> Tensor:
    del count_mask
    _require_native_matmul_state(native_matmul_state)
    if weight.shape[0] == 0:
        return weight.new_empty((*count.shape[:-1], 0))
    if left.numel() == 0:
        with cuda_device_context(left.device):
            return triton_empty_outer_epilogue_channels(
                count,
                weight.shape[0],
                bias,
                output_dtype=weight.dtype,
                divide_before_projection=divide_before_projection,
                denominator_eps=denominator_eps,
                clamp_denominator=clamp_denominator,
            )
    plan = plan or _resolve_contraction_plan(
        left,
        right,
        weight,
        outer_precision,
        projection_precision,
    )
    return _execute_contraction_forward(
        left,
        right,
        count,
        weight,
        bias,
        plan,
        native_matmul_state,
        divide_before_projection,
        denominator_eps,
        clamp_denominator,
    )


@torch.library.custom_op(
    "oops::_msa_contraction_active_forward",
    mutates_args=(),
    device_types="cuda",
    schema=_MSA_CONTRACTION_SCHEMA,
)
def _msa_contraction_forward(
    left: Tensor,
    right: Tensor,
    count: Tensor,
    count_mask: Tensor | None,
    weight: Tensor,
    bias: Tensor | None,
    outer_precision: str,
    projection_precision: str,
    native_matmul_state: int,
    divide_before_projection: bool,
    denominator_eps: float,
    clamp_denominator: bool,
    output_shape: list[int] | None = None,
) -> Tensor:
    if output_shape is not None and _dense_output_live(output_shape) == 0:
        _require_native_matmul_state(native_matmul_state)
        return empty_contiguous(output_shape, device=weight.device, dtype=weight.dtype)
    if count.ndim == 0:
        batch, _, tokens, _ = left.shape
        count = count.expand(batch, tokens, tokens, 1)
    return _msa_contraction_forward_impl(
        left,
        right,
        count,
        count_mask,
        weight,
        bias,
        outer_precision,
        projection_precision,
        native_matmul_state,
        divide_before_projection,
        denominator_eps,
        clamp_denominator,
    )


@torch.library.register_fake(_msa_contraction_forward)
def _msa_contraction_forward_fake(
    left: Tensor,
    right: Tensor,
    count: Tensor,
    count_mask: Tensor | None,
    weight: Tensor,
    bias: Tensor | None,
    outer_precision: str,
    projection_precision: str,
    native_matmul_state: int,
    divide_before_projection: bool,
    denominator_eps: float,
    clamp_denominator: bool,
    output_shape: list[int] | None = None,
) -> Tensor:
    del (
        right,
        count_mask,
        bias,
        outer_precision,
        projection_precision,
        native_matmul_state,
        divide_before_projection,
        denominator_eps,
    )
    del clamp_denominator
    if output_shape is not None:
        return empty_contiguous(output_shape, device=left.device, dtype=weight.dtype)
    shape = count.shape[:-1] if count.ndim else (left.shape[0], left.shape[2], left.shape[2])
    return torch.empty((*shape, weight.shape[0]), device=left.device, dtype=weight.dtype)


_MSA_CONTRACTION_BACKWARD_SCHEMA = (
    "(Tensor upstream, Tensor? left, Tensor? right, Tensor? count, Tensor? count_mask, "
    "Tensor? weight, Tensor? bias, "
    "str outer_precision, str projection_precision, int native_matmul_state, "
    "bool divide_before_projection, float denominator_eps, "
    "bool clamp_denominator, bool need_left, bool need_right, bool need_weight, "
    "bool need_bias, SymInt? live=None) -> (Tensor?, Tensor?, Tensor?, Tensor?, Tensor?)"
)


def _msa_contraction_bias_gradient(
    upstream: Tensor,
    count: Tensor | None,
    denominator_eps: float,
    clamp_denominator: bool,
) -> Tensor:
    if count is None or upstream.numel() == 0:
        return upstream.sum(dim=(0, 1, 2), dtype=torch.float32).to(upstream.dtype)

    batch, tokens, _, channels = upstream.shape
    count = _compact_pair_count(count)
    queries, keys = _direct_pair_chunk_shape(
        tokens, CONTRACTION_WORKSPACE_BYTES, row_bytes=batch * tokens * channels * torch.float32.itemsize
    )
    gradient = torch.zeros((channels,), device=upstream.device, dtype=torch.float32)
    for start in range(0, tokens, queries):
        stop = min(start + queries, tokens)
        for key_start in range(0, tokens, keys):
            key_stop = min(key_start + keys, tokens)
            chunk = count if count.ndim < 2 else count[:, start:stop, key_start:key_stop]
            denominator = chunk + denominator_eps
            if clamp_denominator:
                denominator = denominator.clamp_min(1)
            gradient.add_((upstream[:, start:stop, key_start:key_stop] / denominator).sum(dim=(0, 1, 2)))
    return gradient.to(upstream.dtype)


def _msa_contraction_backward_impl(
    upstream: Tensor,
    left: Tensor | None,
    right: Tensor | None,
    count: Tensor | None,
    count_mask: Tensor | None,
    weight: Tensor | None,
    bias: Tensor | None,
    outer_precision: str,
    projection_precision: str,
    native_matmul_state: int,
    divide_before_projection: bool,
    denominator_eps: float,
    clamp_denominator: bool,
    need_left: bool,
    need_right: bool,
    need_weight: bool,
    need_bias: bool,
    plan: ContractionPlan | None = None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    with cuda_device_context(upstream.device):
        _require_native_matmul_state(native_matmul_state)
        if left is None:
            return (
                None,
                None,
                None,
                None,
                _msa_contraction_bias_gradient(upstream, count, denominator_eps, clamp_denominator),
            )
        assert right is not None and count is not None and weight is not None
        if upstream.numel() == 0:
            return (
                torch.zeros_like(left) if need_left else None,
                torch.zeros_like(right, memory_format=torch.contiguous_format) if need_right else None,
                _compact_count_mask_adjoint(count_mask, 0, fake=False),
                torch.zeros_like(weight) if need_weight else None,
                torch.zeros_like(bias) if need_bias and bias is not None else None,
            )
        if count.ndim == 0:
            batch, _, tokens, _ = left.shape
            count = count.expand(batch, tokens, tokens, 1)
        if left.numel() == 0:
            grad_bias = None
            if need_bias and bias is not None:
                grad_bias = _msa_contraction_bias_gradient(
                    upstream, None if divide_before_projection else count, denominator_eps, clamp_denominator
                )
            grad_mask = None
            if count_mask is not None:
                mask_live = _count_mask_adjoint_live(upstream, left, count_mask, divide_before_projection)
                count_precision = triton_dot_precision(torch.float32, None, native_matmul_state)
                grad_mask = (
                    _empty_outer_count_mask_gradient(
                        count_mask,
                        upstream,
                        count,
                        bias,
                        denominator_eps,
                        clamp_denominator,
                        count_precision,
                    )
                    if mask_live
                    else _compact_count_mask_adjoint(count_mask, mask_live, fake=False)
                )
            return (
                torch.zeros_like(left) if need_left else None,
                torch.zeros_like(right, memory_format=torch.contiguous_format) if need_right else None,
                grad_mask,
                torch.zeros_like(weight) if need_weight else None,
                grad_bias,
            )
        if (
            plan is None
            or left.dtype != plan.problem.outer_dtype
            or right.dtype != plan.problem.outer_dtype
            or weight.dtype != plan.problem.projection_dtype
        ):
            plan = _resolve_contraction_plan(left, right, weight, outer_precision, projection_precision)

        return _direct_contraction_backward(
            upstream,
            left,
            right,
            plan,
            count,
            count_mask,
            weight,
            bias,
            divide_before_projection,
            denominator_eps,
            clamp_denominator,
            need_left,
            need_right,
            need_weight,
            need_bias,
            native_matmul_state,
        )


@torch.library.custom_op(
    "oops::_msa_contraction_active_backward",
    mutates_args=(),
    device_types="cuda",
    schema=_MSA_CONTRACTION_BACKWARD_SCHEMA,
)
def _msa_contraction_backward(
    upstream: Tensor,
    left: Tensor | None,
    right: Tensor | None,
    count: Tensor | None,
    count_mask: Tensor | None,
    weight: Tensor | None,
    bias: Tensor | None,
    outer_precision: str,
    projection_precision: str,
    native_matmul_state: int,
    divide_before_projection: bool,
    denominator_eps: float,
    clamp_denominator: bool,
    need_left: bool,
    need_right: bool,
    need_weight: bool,
    need_bias: bool,
    live: int | None = None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    if live == 0:
        _require_native_matmul_state(native_matmul_state)
        if left is None:
            return None, None, None, None, upstream.new_zeros((1,))
        return (
            torch.zeros_like(left) if need_left else None,
            torch.zeros_like(right, memory_format=torch.contiguous_format) if need_right else None,
            _compact_count_mask_adjoint(count_mask, 0, fake=False),
            _compact_batch_adjoint(weight, need_weight, 0, fake=False),
            _compact_batch_adjoint(bias, need_bias, 0, fake=False),
        )
    return _msa_contraction_backward_impl(
        upstream,
        left,
        right,
        count,
        count_mask,
        weight,
        bias,
        outer_precision,
        projection_precision,
        native_matmul_state,
        divide_before_projection,
        denominator_eps,
        clamp_denominator,
        need_left,
        need_right,
        need_weight,
        need_bias,
    )


@torch.library.register_fake(_msa_contraction_backward)
def _msa_contraction_backward_fake(
    upstream: Tensor,
    left: Tensor | None,
    right: Tensor | None,
    count: Tensor | None,
    count_mask: Tensor | None,
    weight: Tensor | None,
    bias: Tensor | None,
    outer_precision: str,
    projection_precision: str,
    native_matmul_state: int,
    divide_before_projection: bool,
    denominator_eps: float,
    clamp_denominator: bool,
    need_left: bool,
    need_right: bool,
    need_weight: bool,
    need_bias: bool,
    live: int | None = None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    del outer_precision, projection_precision, native_matmul_state, denominator_eps, clamp_denominator
    live = 1 if live is None else live
    if left is None:
        shape = compact_shape((upstream.shape[-1],), live)
        return None, None, None, None, upstream.new_empty(shape)
    assert right is not None and count is not None and weight is not None
    mask_live = (
        0 if count_mask is None else _count_mask_adjoint_live(upstream, left, count_mask, divide_before_projection)
    )
    return (
        torch.empty_like(left) if need_left else None,
        torch.empty_like(right, memory_format=torch.contiguous_format) if need_right else None,
        _compact_count_mask_adjoint(count_mask, mask_live, fake=True),
        _compact_batch_adjoint(weight, need_weight, live, fake=True),
        _compact_batch_adjoint(bias, need_bias, live, fake=True),
    )


def _msa_contraction_forward_setup_context(
    ctx,
    inputs: tuple,
    output: Tensor,
) -> None:
    del output
    (
        left,
        right,
        count,
        count_mask,
        weight,
        bias,
        outer_precision,
        projection_precision,
        native_matmul_state,
        divide_before,
        eps,
        clamp,
        *_,
    ) = inputs
    output_shape = inputs[12] if len(inputs) > 12 else None
    ctx.live = None if output_shape is None else _dense_output_live(output_shape)
    need_left, need_right, _, need_mask, need_weight, need_bias = ctx.needs_input_grad[:6]
    ctx.bias_only = need_bias and not (need_left or need_right or need_mask or need_weight)
    if ctx.bias_only:
        ctx.save_for_backward(None if divide_before else count)
        if ctx.live is not None:
            ctx.bias_shape = bias.shape
    else:
        ctx.save_for_backward(left, right, count, count_mask if need_mask else None, weight, bias)
    ctx.outer_precision = outer_precision
    ctx.projection_precision = projection_precision
    ctx.native_matmul_state = native_matmul_state
    ctx.divide_before_projection = divide_before
    ctx.denominator_eps = eps
    ctx.clamp_denominator = clamp


def _msa_contraction_forward_autograd_backward(
    ctx,
    upstream: Tensor,
    *,
    eager: bool = False,
) -> tuple[Tensor | None, ...]:
    if ctx.bias_only:
        (count,) = ctx.saved_tensors
        left = right = count_mask = weight = bias = None
    else:
        left, right, count, count_mask, weight, bias = ctx.saved_tensors
    need_left, need_right, _, _, need_weight, need_bias = ctx.needs_input_grad[:6]
    arguments = (
        upstream,
        left,
        right,
        count,
        count_mask,
        weight,
        bias,
        ctx.outer_precision,
        ctx.projection_precision,
        ctx.native_matmul_state,
        ctx.divide_before_projection,
        ctx.denominator_eps,
        ctx.clamp_denominator,
        need_left,
        need_right,
        need_weight,
        need_bias,
    )
    if ctx.live is not None:
        live = ctx.live
        grad_left, grad_right, grad_mask, grad_weight, grad_bias = _msa_contraction_backward(*arguments, live)
        if ctx.bias_only:
            grad_bias = restore_compact_view(grad_bias, ctx.bias_shape, live)
        else:
            grad_weight, grad_bias = restore_compact_gradients((grad_weight, grad_bias), (weight, bias), live)
        grads = (grad_left, grad_right, grad_mask, grad_weight, grad_bias)
    else:
        grads = (
            _msa_contraction_backward_impl(*arguments, plan=ctx.plan)
            if eager and not torch.is_grad_enabled()
            else _msa_contraction_backward(*arguments)
        )
    grad_left, grad_right, grad_mask, grad_weight, grad_bias = grads
    if grad_mask is not None:
        assert left is not None and count_mask is not None
        mask_live = _count_mask_adjoint_live(upstream, left, count_mask, ctx.divide_before_projection)
        (grad_mask,) = restore_compact_gradients((grad_mask,), (count_mask,), mask_live)
    return (
        grad_left,
        grad_right,
        None,
        grad_mask,
        grad_weight,
        grad_bias,
        *((None,) * (len(ctx.needs_input_grad) - 6 - int(eager))),
    )


torch.library.register_autograd(
    _msa_contraction_forward,
    _msa_contraction_forward_autograd_backward,
    setup_context=_msa_contraction_forward_setup_context,
)


class _EagerMSAContraction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *inputs):
        output = _msa_contraction_forward_impl(*inputs)
        _msa_contraction_forward_setup_context(ctx, inputs[:-1], output)
        ctx.plan = inputs[-1]
        return output

    @staticmethod
    def backward(ctx, upstream):
        return (*_msa_contraction_forward_autograd_backward(ctx, upstream, eager=True), None)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in (
    "_msa_contraction_active_forward",
    "_msa_contraction_active_backward",
):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)
