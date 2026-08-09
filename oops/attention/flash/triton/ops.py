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

from dataclasses import replace

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.attention._layout import compact_attention_view
from oops.runtime import is_compiling, is_external_fake, matmul_precision
from oops.runtime import needs_grad as tensors_need_grad

from .contract import FlashAttentionBackend, PreparedAttention
from .generic import run_attention_forward
from .problem import attention_bias_modifies_probabilities, attention_score_result


def prepare_attention_mask(mask: Tensor) -> Tensor:
    view = compact_attention_view(mask)
    packed = view.to(dtype=torch.int16, memory_format=torch.contiguous_format)
    if view is mask:
        return packed
    strides = tuple(
        0 if statically_known_true(stride == 0) else prepared_stride
        for stride, prepared_stride in zip(mask.stride(), packed.stride(), strict=True)
    )
    return packed.as_strided(mask.shape, strides)


def dispatch_attention(
    backend: FlashAttentionBackend,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    bias: Tensor | None,
    scale: float | None,
    inference_op,
    forward_op,
    prepared: PreparedAttention | None = None,
) -> Tensor:
    needs_grad = tensors_need_grad(query, key, value, bias)
    if needs_grad and mask is not None:
        previous_strides = mask.stride()
        mask = prepare_attention_mask(mask)
        if prepared is not None and mask.stride() != previous_strides:
            prepared = replace(
                prepared,
                problem=backend.bind_problem(query, key, value, mask, bias, bind_launch_strides=True),
            )
    precision = prepared.precision if prepared is not None else matmul_precision(query.dtype, backend.float32_dot)
    if prepared is None:
        compiling = is_compiling()
        external_fake = False if compiling else is_external_fake(query)
    else:
        compiling = external_fake = False
    if not needs_grad:
        if not compiling and not external_fake:
            return run_attention_forward(
                backend,
                query,
                key,
                value,
                mask,
                bias,
                scale=scale,
                precision=precision,
                write_lse=False,
                prepared=prepared,
            )[0]
        return inference_op(query, key, value, mask, bias, scale, precision)
    save_output = query.requires_grad or key.requires_grad
    if bias is not None:
        save_output = save_output or (bias.requires_grad and attention_bias_modifies_probabilities(bias))
    output, _, _ = forward_op(query, key, value, mask, bias, scale, precision, save_output)
    return output


def fake_attention_forward(
    query: Tensor, scale: float | None, *, contiguous_zero_scale: bool = True, save_output: bool = True
) -> tuple[Tensor, Tensor, Tensor | None]:
    contiguous = contiguous_zero_scale and scale == 0.0
    return (
        attention_score_result(query, contiguous=contiguous),
        query.new_empty(query.shape[:-1], dtype=torch.int64),
        (
            attention_score_result(query, contiguous=contiguous, dtype=torch.float32)
            if save_output and query.dtype != torch.float32
            else None
        ),
    )


def fake_attention_backward(
    backend: FlashAttentionBackend,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    bias: Tensor | None,
    scale: float | None,
    need_grad_query: bool,
    need_grad_key: bool,
    need_grad_value: bool,
    need_grad_bias: bool,
    *,
    contiguous_zero_scale: bool = True,
    segmented: bool = False,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    grad_bias = None
    if bias is not None and need_grad_bias:
        contiguous_bias = not segmented and backend.contiguous_fake_bias_gradient
        memory_format = torch.contiguous_format if contiguous_bias else torch.preserve_format
        grad_bias = torch.empty_like(bias, memory_format=memory_format)
    contiguous = contiguous_zero_scale and scale == 0.0
    gradients = (
        attention_score_result(query, contiguous=contiguous) if need_grad_query else None,
        attention_score_result(key, contiguous=contiguous) if need_grad_key else None,
        torch.empty_like(value) if need_grad_value else None,
        grad_bias,
    )
    live = torch.sym_min(1, query.numel()) * torch.sym_min(1, key.numel())
    if statically_known_true(live == 1):
        return gradients
    grad_query, grad_key, grad_value, grad_bias = (
        (
            torch.empty_strided(
                item.shape,
                tuple(live * stride for stride in item.stride()),
                device=item.device,
                dtype=item.dtype,
            )
            if item is not None
            else None
        )
        for item in gradients
    )
    return grad_query, grad_key, grad_value, grad_bias


def setup_attention_outputs(ctx, outputs: tuple[Tensor, Tensor, Tensor | None]) -> tuple[Tensor, Tensor]:
    output, lse, unrounded = outputs
    ctx.set_materialize_grads(False)
    if unrounded is None:
        ctx.mark_non_differentiable(lse)
        return output, lse
    ctx.mark_non_differentiable(lse, unrounded)
    return unrounded, lse


def setup_attention_context(ctx, inputs, output) -> None:
    query, key, value, mask, bias, scale, precision, save_output = inputs
    attention_output, lse = setup_attention_outputs(ctx, output)
    ctx.scale = scale
    ctx.precision = precision
    # A dV-only backward never dereferences the V/output placeholder slots.
    ctx.save_for_backward(
        query, key, value if save_output else None, mask, bias, attention_output if save_output else None, lse
    )


def make_attention_backward(backward_op):
    def backward(ctx, grad_output: Tensor, grad_lse: Tensor | None, grad_unrounded: Tensor | None):
        query, key, value, mask, bias, output, lse = ctx.saved_tensors
        if value is None:
            value, output = key, query
        need_grad_query, need_grad_key, need_grad_value = ctx.needs_input_grad[:3]
        grad_query, grad_key, grad_value, grad_bias = backward_op(
            grad_output,
            query,
            key,
            value,
            mask,
            bias,
            output,
            lse,
            ctx.scale,
            ctx.precision,
            need_grad_query,
            need_grad_key,
            need_grad_value,
            ctx.needs_input_grad[4],
        )
        return grad_query, grad_key, grad_value, None, grad_bias, None, None, None

    return backward
