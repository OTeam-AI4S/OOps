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

from collections.abc import Callable
from functools import lru_cache

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.utils._python_dispatch import is_in_torch_dispatch_mode

from oops.attention.flash.triton import prepare_attention_mask
from oops.runtime import (
    compact_shape,
    cuda_device_context,
    forward_mode_active,
    functorch_transforms_active,
    is_compiling,
    matmul_precision,
    plain_tensor_call,
    restore_compact_view,
)
from oops.runtime.capture import copy_captured_metadata

from .generic import (
    _lse_storage,
    _run_backward,
    _run_forward,
    _run_inference,
)
from .kernel import SAMPLE_TABLE_WIDTH


def uniform_sample_table(
    num_samples: int,
    groups: int,
    cols: int,
    num_heads: int,
    bias_groups: int,
    device: torch.device,
) -> Tensor:
    r"""Table columns: cell_start, cols, groups, bias_start, bias_groups,
    bias_group_stride, bias_head_stride, cell_stride.
    """
    build_on_device = is_compiling() or is_in_torch_dispatch_mode() or functorch_transforms_active()
    if not build_on_device and device.type == "cuda":
        with cuda_device_context(device):
            if torch.cuda.is_current_stream_capturing():
                rows = _uniform_sample_parameters(groups, cols, num_heads, bias_groups)
                parameters = copy_captured_metadata(torch.tensor(rows, device="cpu", dtype=torch.int64), device)
                samples = torch.arange(num_samples, device=device, dtype=torch.int64)[:, None]
                return torch.addcmul(parameters[0], samples, parameters[1])
    if build_on_device:
        block = 0 if statically_known_true(bias_groups == 0) else cols * cols
        sample = torch.arange(num_samples, device=device, dtype=torch.int64)
        columns = (
            sample * (groups * cols),
            sample * 0 + cols,
            sample * 0 + groups,
            sample * (bias_groups * num_heads * block),
            sample * 0 + torch.sym_max(bias_groups, 1),
            sample * 0 + num_heads * block,
            sample * 0 + block,
            sample * 0 + 1,
        )
        return torch.stack(columns, dim=1)
    result, creator = _cached_uniform_sample_table(num_samples, groups, cols, num_heads, bias_groups, device)
    if creator is not None:
        stream = torch.cuda.current_stream(device)
        if stream != creator:
            result.record_stream(stream)
    return result


def _uniform_sample_parameters(
    groups: int, cols: int, num_heads: int, bias_groups: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    block = 0 if bias_groups == 0 else cols * cols
    base = (0, cols, groups, 0, max(bias_groups, 1), num_heads * block, block, 1)
    step = (groups * cols, 0, 0, bias_groups * num_heads * block, 0, 0, 0, 0)
    return base, step


@lru_cache(maxsize=256)
@torch.inference_mode(False)
def _cached_uniform_sample_table(
    num_samples: int, groups: int, cols: int, num_heads: int, bias_groups: int, device: torch.device
) -> tuple[Tensor, torch.cuda.Stream | None]:
    # Cached geometry must remain saveable by later autograd calls.
    base, step = _uniform_sample_parameters(groups, cols, num_heads, bias_groups)
    rows = [(sample * step[0], *base[1:3], sample * step[3], *base[4:]) for sample in range(num_samples)]
    result = torch.tensor(rows, dtype=torch.int64, device=device).reshape(num_samples, SAMPLE_TABLE_WIDTH)
    creator = torch.cuda.current_stream(device) if result.is_cuda else None
    return result, creator


def triton_triangle_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    bias: Tensor | None,
    sample_table: Tensor,
    *,
    uniform_groups: int,
    uniform_cols: int,
    bias_shared_only: bool,
    qkv_transposed: bool,
    mask_transposed: bool,
    scale: float | None,
    semantic: bool,
    bias_owner: Tensor | None = None,
) -> Tensor:
    precision = matmul_precision(query.dtype)
    if bias_owner is not None:
        assert bias is not None
        bias = bias.detach()
    operands = tuple(operand for operand in (query, key, value, bias, bias_owner) if operand is not None)
    needs_grad = torch.is_grad_enabled() and any(operand.requires_grad for operand in operands)
    if mask is not None and not statically_known_true(query.numel() == 0):
        # Pack the physical mask before restoring its broadcast strides.
        if mask.ndim and not statically_known_true(query.numel() > 0):
            mask = mask.narrow(0, 0, mask.shape[0] * torch.sym_min(query.numel(), 1))
        mask = prepare_attention_mask(mask)
    lean = not semantic and plain_tensor_call(*operands, sample_table) and not forward_mode_active(*operands)
    arguments = (
        query,
        key,
        value,
        mask,
        bias,
        sample_table,
        uniform_groups,
        uniform_cols,
        bias_shared_only,
        qkv_transposed,
        mask_transposed,
        scale,
        precision,
    )
    if needs_grad:
        bias_input = bias if bias_owner is None else bias_owner
        save_output = query.requires_grad or key.requires_grad or (bias_input is not None and bias_input.requires_grad)
        if lean:
            output, _, _ = _TriangleAttention.apply(*arguments, save_output, bias_owner)
        else:
            output, _, _ = _triangle_attention_training_forward(*arguments, save_output, bias_owner)
        return output
    return _run_inference(*arguments) if lean else _triangle_attention_inference(*arguments)


def _empty_triangle_attention_gradients(gradient: Tensor | None, bias_spec, needs):
    if gradient is None:
        return None, None, None, None
    qkv = tuple(gradient if needed else None for needed in needs)
    grad_bias = None
    if bias_spec is not None:
        shape, dtype = bias_spec
        grad_bias = torch.zeros((), device=gradient.device, dtype=dtype).expand(shape)
    return *qkv, grad_bias


def _concrete_bias_shared_only(query: Tensor, bias: Tensor | None, shared_only: bool) -> bool:
    # Fake/schema dispatch may only know a conservative hint. Opaque CUDA execution
    # has concrete dense dimensions; packed samples retain their own layout metadata.
    if query.dim() >= 4 and bias is not None:
        return bias.shape[-4] == 1
    return shared_only


_FORWARD_SCHEMA = (
    "(Tensor query, Tensor key, Tensor value, Tensor? mask, Tensor? bias, Tensor sample_table, "
    "SymInt uniform_groups, SymInt uniform_cols, bool bias_shared_only, bool qkv_transposed, "
    "bool mask_transposed, float? scale, str precision, bool save_output, Tensor? bias_owner)"
    " -> (Tensor, Tensor?, Tensor)"
)


_BACKWARD_SCHEMA = (
    "(Tensor grad_output, Tensor query, Tensor key, Tensor value, Tensor? mask, Tensor? bias, "
    "Tensor output, Tensor lse, Tensor sample_table, SymInt uniform_groups, SymInt uniform_cols, "
    "bool bias_shared_only, bool qkv_transposed, bool mask_transposed, "
    "float? scale, str precision, bool need_grad_query, bool need_grad_key, bool need_grad_value, "
    "bool need_grad_bias, SymInt[]? bias_owner_shape) -> (Tensor?, Tensor?, Tensor?, Tensor?)"
)


@torch.library.custom_op(
    "oops::_triangle_attention_training_forward_cuda", mutates_args=(), device_types="cuda", schema=_FORWARD_SCHEMA
)
def _triangle_attention_training_forward(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    bias: Tensor | None,
    sample_table: Tensor,
    uniform_groups: int,
    uniform_cols: int,
    bias_shared_only: bool,
    qkv_transposed: bool,
    mask_transposed: bool,
    scale: float | None,
    precision: str,
    save_output: bool,
    bias_owner: Tensor | None,
) -> tuple[Tensor, Tensor | None, Tensor]:
    bias_shared_only = _concrete_bias_shared_only(query, bias, bias_shared_only)

    return _run_forward(
        query,
        key,
        value,
        mask,
        bias,
        sample_table,
        uniform_groups,
        uniform_cols,
        bias_shared_only,
        qkv_transposed,
        mask_transposed,
        scale,
        precision,
        save_output,
    )


@torch.library.register_fake(_triangle_attention_training_forward)
def _triangle_attention_training_forward_fake(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    bias: Tensor | None,
    sample_table: Tensor,
    uniform_groups: int,
    uniform_cols: int,
    bias_shared_only: bool,
    qkv_transposed: bool,
    mask_transposed: bool,
    scale: float | None,
    precision: str,
    save_output: bool,
    bias_owner: Tensor | None,
) -> tuple[Tensor, Tensor | None, Tensor]:
    raw = torch.empty_like(query, dtype=torch.float32) if save_output and query.dtype != torch.float32 else None
    return torch.empty_like(query), raw, _lse_storage(query)


_INFERENCE_SCHEMA = (
    "(Tensor query, Tensor key, Tensor value, Tensor? mask, Tensor? bias, Tensor sample_table, "
    "SymInt uniform_groups, SymInt uniform_cols, bool bias_shared_only, bool qkv_transposed, "
    "bool mask_transposed, float? scale, str precision) -> Tensor"
)


@torch.library.custom_op(
    "oops::_triangle_attention_inference_cuda", mutates_args=(), device_types="cuda", schema=_INFERENCE_SCHEMA
)
def _triangle_attention_inference(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    bias: Tensor | None,
    sample_table: Tensor,
    uniform_groups: int,
    uniform_cols: int,
    bias_shared_only: bool,
    qkv_transposed: bool,
    mask_transposed: bool,
    scale: float | None,
    precision: str,
) -> Tensor:
    bias_shared_only = _concrete_bias_shared_only(query, bias, bias_shared_only)

    return _run_inference(
        query,
        key,
        value,
        mask,
        bias,
        sample_table,
        uniform_groups,
        uniform_cols,
        bias_shared_only,
        qkv_transposed,
        mask_transposed,
        scale,
        precision,
    )


@torch.library.register_fake(_triangle_attention_inference)
def _triangle_attention_inference_fake(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    bias: Tensor | None,
    sample_table: Tensor,
    uniform_groups: int,
    uniform_cols: int,
    bias_shared_only: bool,
    qkv_transposed: bool,
    mask_transposed: bool,
    scale: float | None,
    precision: str,
) -> Tensor:
    return torch.empty_like(query)


@torch.library.custom_op(
    "oops::_triangle_attention_backward_cuda", mutates_args=(), device_types="cuda", schema=_BACKWARD_SCHEMA
)
def _triangle_attention_backward(
    grad_output: Tensor,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    bias: Tensor | None,
    output: Tensor,
    lse: Tensor,
    sample_table: Tensor,
    uniform_groups: int,
    uniform_cols: int,
    bias_shared_only: bool,
    qkv_transposed: bool,
    mask_transposed: bool,
    scale: float | None,
    precision: str,
    need_grad_query: bool,
    need_grad_key: bool,
    need_grad_value: bool,
    need_grad_bias: bool,
    bias_owner_shape: list[int] | None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    bias_shared_only = _concrete_bias_shared_only(query, bias, bias_shared_only)

    return _run_backward(
        grad_output,
        query,
        key,
        value,
        mask,
        bias,
        output,
        lse,
        sample_table,
        uniform_groups,
        uniform_cols,
        bias_shared_only,
        qkv_transposed,
        mask_transposed,
        scale,
        precision,
        need_grad_query,
        need_grad_key,
        need_grad_value,
        need_grad_bias,
        bias_owner_shape=bias_owner_shape,
    )


@torch.library.register_fake(_triangle_attention_backward)
def _triangle_attention_backward_fake(
    grad_output: Tensor,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    bias: Tensor | None,
    output: Tensor,
    lse: Tensor,
    sample_table: Tensor,
    uniform_groups: int,
    uniform_cols: int,
    bias_shared_only: bool,
    qkv_transposed: bool,
    mask_transposed: bool,
    scale: float | None,
    precision: str,
    need_grad_query: bool,
    need_grad_key: bool,
    need_grad_value: bool,
    need_grad_bias: bool,
    bias_owner_shape: list[int] | None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    grad_bias = None
    if need_grad_bias and bias is not None:
        shape = tuple(bias_owner_shape if bias_owner_shape is not None else bias.shape)
        live = torch.sym_min(query.numel(), 1)
        grad_bias = torch.empty(compact_shape(shape, live), dtype=bias.dtype, device=bias.device)
    return (
        torch.empty_like(query) if need_grad_query else None,
        torch.empty_like(key) if need_grad_key else None,
        torch.empty_like(value) if need_grad_value else None,
        grad_bias,
    )


def _setup_context(ctx, inputs, output) -> None:
    query, key, value, mask, bias, sample_table, *scalars, save_output, bias_owner = inputs
    attention_output, raw, lse = output
    ctx.bias_owner_shape = None if bias_owner is None else list(bias_owner.shape)
    ctx.need_bias = ctx.needs_input_grad[4] or ctx.needs_input_grad[len(inputs) - 1]
    ctx.scalars = scalars
    ctx.set_materialize_grads(False)
    if raw is None:
        ctx.mark_non_differentiable(lse)
    else:
        ctx.mark_non_differentiable(raw, lse)
    ctx.empty = statically_known_true(query.numel() == 0)
    if ctx.empty:
        ctx.bias_spec = ((bias_owner if bias_owner is not None else bias).shape, bias.dtype) if ctx.need_bias else None
        return
    delta_source = attention_output if raw is None else raw
    ctx.save_for_backward(
        query, key, value if save_output else None, mask, bias, delta_source if save_output else None, lse, sample_table
    )


def _backward_from_context(ctx, grad_output: Tensor, *, semantic: bool):
    if ctx.empty:
        grad_query, grad_key, grad_value, grad_bias = _empty_triangle_attention_gradients(
            grad_output, ctx.bias_spec, ctx.needs_input_grad[:3]
        )
        return _input_gradients(ctx, grad_query, grad_key, grad_value, grad_bias)
    query, key, value, mask, bias, output, lse, sample_table = ctx.saved_tensors
    ctx.maybe_clear_saved_tensors()
    if value is None:
        value = output = query
    backward: Callable = _triangle_attention_backward if semantic else _run_backward
    gradients = backward(
        grad_output,
        query,
        key,
        value,
        mask,
        bias,
        output,
        lse,
        sample_table,
        *ctx.scalars,
        need_grad_query=ctx.needs_input_grad[0],
        need_grad_key=ctx.needs_input_grad[1],
        need_grad_value=ctx.needs_input_grad[2],
        need_grad_bias=ctx.need_bias,
        bias_owner_shape=ctx.bias_owner_shape,
    )
    grad_query, grad_key, grad_value, grad_bias = gradients
    if grad_bias is not None:
        live = torch.sym_min(query.numel(), 1)
        if not statically_known_true(live == 1):
            shape = ctx.bias_owner_shape if ctx.bias_owner_shape is not None else bias.shape
            grad_bias = restore_compact_view(grad_bias, tuple(shape), live)
    return _input_gradients(ctx, grad_query, grad_key, grad_value, grad_bias)


def _input_gradients(ctx, grad_query, grad_key, grad_value, grad_bias):
    if ctx.bias_owner_shape is None:
        return grad_query, grad_key, grad_value, None, grad_bias, *((None,) * 10)
    return grad_query, grad_key, grad_value, *((None,) * 11), grad_bias


def _autograd_backward(ctx, grad_output: Tensor, _grad_raw: Tensor | None, _grad_lse: Tensor | None):
    return _backward_from_context(ctx, grad_output, semantic=True)


def _plain_autograd_backward(ctx, grad_output: Tensor, _grad_raw: Tensor | None, _grad_lse: Tensor | None):
    return _backward_from_context(ctx, grad_output, semantic=torch.is_grad_enabled())


class _TriangleAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *inputs):
        output = _run_forward(*inputs[:-1])
        _setup_context(ctx, inputs, output)
        return output

    backward = staticmethod(_plain_autograd_backward)


torch.library.register_autograd(_triangle_attention_training_forward, _autograd_backward, setup_context=_setup_context)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in (
    "_triangle_attention_training_forward_cuda",
    "_triangle_attention_inference_cuda",
    "_triangle_attention_backward_cuda",
):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)
