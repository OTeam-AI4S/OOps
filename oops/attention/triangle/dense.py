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
from torch._prims_common import is_contiguous
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    STANDARD_FLOAT_DTYPES,
    describe_tensor,
    empty_contiguous,
    is_compiling,
    is_tracing,
    needs_grad,
    require_no_forward_mode,
    require_same_device,
    require_shape,
    require_strided,
    unsupported,
)

from . import triton as _triton
from .packed import _OPERATOR, _pack_operand, _require_bool_mask
from .triton.ops import _empty_triangle_attention_gradients


@torch.compiler.allow_in_graph
class _EmptyTriangleAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, bias):
        ctx.bias_spec = (bias.shape, bias.dtype) if ctx.needs_input_grad[3] else None
        ctx.set_materialize_grads(False)
        return empty_contiguous(query.shape, device=query.device, dtype=query.dtype)

    @staticmethod
    def backward(ctx, gradient):
        return _empty_triangle_attention_gradients(gradient, ctx.bias_spec, ctx.needs_input_grad[:3])


def _triangle_attention_dense(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    triangle_bias: Tensor | None,
    scale: float | None,
    *,
    bias_owner: Tensor | None = None,
) -> Tensor:
    require_no_forward_mode(_OPERATOR, query, key, value, triangle_bias)
    _check_dense_shapes(query, key, value, mask, triangle_bias)
    require_same_device(_OPERATOR, query, key, value, mask, triangle_bias)
    require_strided(_OPERATOR, query, key, value, mask, triangle_bias)
    _require_bool_mask(mask)
    shape = query.shape
    if (
        statically_known_true(query.numel() == 0)
        and query.is_cuda
        and query.dtype in STANDARD_FLOAT_DTYPES
        and key.dtype == value.dtype == query.dtype
        and (scale is None or isinstance(scale, (int, float, torch.SymFloat)))
        and (triangle_bias is None or triangle_bias.dtype in (query.dtype, torch.float32))
    ):
        if not needs_grad(query, key, value, triangle_bias):
            return empty_contiguous(shape, device=query.device, dtype=query.dtype)
        return _EmptyTriangleAttention.apply(query, key, value, triangle_bias)
    batch = prod(shape[:-4])
    rows, cols, num_heads, head_size = shape[-4:]
    if is_compiling():
        torch._dynamo.mark_static(query, -1)
    packed_query, packed_key, packed_value, transposed = _packed_qkv(query, key, value)
    bias_groups = 0 if triangle_bias is None else triangle_bias.shape[-4]
    sample_table = _triton.uniform_sample_table(batch, rows, cols, num_heads, bias_groups, query.device)
    if not _triton.supports_triangle_attention(
        packed_query,
        packed_key,
        packed_value,
        mask,
        triangle_bias,
        sample_table,
    ):
        raise unsupported(
            _OPERATOR,
            "requires CUDA float16/bfloat16/float32 q/k/v of one dtype and shape with a launchable head size, "
            "a bool mask broadcastable to (*prefix, rows, cols), and a (*prefix, rows|1, num_heads, cols, cols) "
            "bias in the q/k/v dtype or float32",
            query=describe_tensor(query),
            key=describe_tensor(key),
            value=describe_tensor(value),
            mask=describe_tensor(mask),
            triangle_bias=describe_tensor(triangle_bias),
        )
    packed_output = _triton.triton_triangle_attention(
        packed_query,
        packed_key,
        packed_value,
        mask,
        triangle_bias,
        sample_table,
        uniform_groups=rows,
        uniform_cols=cols,
        bias_shared_only=statically_known_true(bias_groups == 1),
        qkv_transposed=transposed,
        mask_transposed=False,
        scale=scale,
        semantic=is_compiling(),
        bias_owner=bias_owner,
    )
    return packed_output.transpose(-4, -3) if transposed else packed_output


def _check_dense_shapes(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    triangle_bias: Tensor | None,
) -> None:
    if query.dim() < 4:
        raise ValueError(
            "triangle_attention query must be (*prefix, rows, cols, num_heads, head_size) of rank at least 4, "
            f"got rank {query.dim()}"
        )
    same_shape = "triangle_attention query, key, and value must have the same shape"
    if key.dim() != query.dim() or value.dim() != query.dim():
        raise ValueError(same_shape)
    for operand in (key, value):
        for actual, expected in zip(operand.shape, query.shape, strict=True):
            require_shape(actual == expected, same_shape)
    if mask is not None:
        target = tuple(query.shape[:-2])
        message = "triangle_attention mask must broadcast to the query's (*prefix, rows, cols)"
        if mask.dim() > len(target):
            raise ValueError(message)
        for size, extent in zip(reversed(mask.shape), reversed(target)):
            require_shape((size == 1) | (size == extent), message)
    if triangle_bias is not None:
        *prefix, rows, cols, num_heads, _head_size = query.shape
        shape = tuple(triangle_bias.shape)
        message = "triangle_attention triangle_bias must match (*prefix, rows|1, num_heads, cols, cols)"
        if triangle_bias.dim() != query.dim():
            raise ValueError(message)
        for actual, extent in zip(shape[: len(prefix)], prefix, strict=True):
            require_shape(actual == extent, message)
        require_shape((shape[len(prefix)] == 1) | (shape[len(prefix)] == rows), message)
        for actual, extent in zip(shape[len(prefix) + 1 :], (num_heads, cols, cols), strict=True):
            require_shape(actual == extent, message)


def _packed_qkv(query: Tensor, key: Tensor, value: Tensor) -> tuple[Tensor, Tensor, Tensor, bool]:
    orientations = tuple(_pair_orientation(tensor) for tensor in (query, key, value))
    transposed = orientations[0] is True and all(orientation is True for orientation in orientations)
    coalesce = not transposed and not all(orientation is False for orientation in orientations)

    def pack(tensor: Tensor) -> Tensor:
        if coalesce:
            tensor = _pack_operand(tensor)
        if transposed:
            tensor = tensor.transpose(-4, -3)
        return tensor

    packed_query = pack(query)
    packed_key = packed_query if key is query else pack(key)
    packed_value = packed_query if value is query else packed_key if value is key else pack(value)
    return packed_query, packed_key, packed_value, transposed


def _pair_orientation(tensor: Tensor) -> bool | None:
    r"""False: row-major; True: swapped pair axes; None: neither layout."""
    if is_tracing(tensor):
        if is_contiguous(tensor, false_if_dde=True):
            return False
        return True if is_contiguous(tensor.transpose(-4, -3), false_if_dde=True) else None
    if tensor.is_contiguous():
        return False
    return True if tensor.transpose(-4, -3).is_contiguous() else None
