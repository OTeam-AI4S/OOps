# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from math import prod
from typing import NamedTuple

import torch
from danling.tensors import NestedTensor
from torch import Tensor
from torch._dynamo.comptime import comptime
from torch.fx.experimental.symbolic_shapes import has_free_unbacked_symbols, statically_known_true

from oops.runtime import (
    describe_tensor,
    is_compiling,
    is_tracing,
    require_same_device,
    require_shape,
    require_shape_match,
    require_strided,
    unsupported,
)
from oops.runtime.capture import copy_cpu_geometry_to_cuda, needs_capture_safe_copy
from oops.runtime.nested import wrap_nested_channels

from . import triton as _triton
from .empty import _empty_factorized_linear
from .execution import _fused_forward
from .native import (
    _canonicalize_factorized_linear_nested_metadata,
    _validate_factorized_linear_nested_metadata,
)
from .packed import _EagerPlan, _segmented_forward
from .precision import (
    _defer_factorized_layout,
    _factorized_linear_prepared_dtype,
    _prepare_factorized_linear_operand,
    _resolve_factorized_linear_precisions,
)
from .triton.generic import _reverse_factorized_token_columns


def _factorized_linear_nested(
    pair_features: NestedTensor,
    token_features: NestedTensor,
    weight: Tensor,
    bias: Tensor | None,
    pair_prefix_size: int,
) -> NestedTensor:
    pair_values, token_values, pair_layout, token_layout = _canonical_nested_inputs(
        pair_features,
        token_features,
        weight,
        bias,
        pair_prefix_size,
    )
    require_same_device("factorized_linear", pair_values, token_values, weight, bias)
    require_strided("factorized_linear", pair_values, token_values, weight, bias)
    operands = (pair_values, token_values, weight) if bias is None else (pair_values, token_values, weight, bias)
    dtype = _factorized_linear_prepared_dtype(operands)
    output_shape = (*_packed_value_shape(pair_values, pair_layout)[:-1], weight.shape[0])
    if statically_known_true(prod(output_shape) == 0):
        output = _empty_factorized_linear(pair_values, token_values, weight, bias, output_shape, dtype)
        return _wrap_result(pair_features, pair_values.shape[-1], pair_layout, output)

    if pair_layout.tokens is not None:
        return _rectangular_nested_forward(
            pair_features,
            pair_values,
            token_values,
            pair_layout,
            token_layout,
            weight,
            bias,
            pair_prefix_size,
            dtype,
        )

    defer_layout = _defer_factorized_layout(pair_values)
    packed_dims = (1, 1)
    if defer_layout:
        packed_dims = max(1, len(pair_layout.packed_shape)), max(1, len(token_layout.packed_shape))
    else:
        pair_values = _flatten_packed_values(pair_values, pair_layout)
        token_values = _flatten_packed_values(token_values, token_layout)
    if not defer_layout:
        if pair_layout.reversed_tokens:
            weight = _reverse_factorized_token_columns(weight, pair_prefix_size, token_values.shape[-1])
        operands = (pair_values, token_values, weight) if bias is None else (pair_values, token_values, weight, bias)
        prepared = tuple(_prepare_factorized_linear_operand(tensor, dtype) for tensor in operands)
        pair_values, token_values, weight = prepared[:3]
        bias = None if bias is None else prepared[3]

    device = pair_values.device
    compiling = is_compiling()
    if needs_capture_safe_copy(pair_values):
        token_offsets = _packed_offsets(token_features, token_layout, 1)
        pair_offsets = _packed_offsets(pair_features, pair_layout, 2)
        offsets = copy_cpu_geometry_to_cuda(torch.stack((token_offsets, pair_offsets)), device)
        device_token_offsets, device_pair_offsets = offsets.unbind()
    else:
        device_token_offsets = _packed_offsets(token_features, token_layout, 1, device=device)
        device_pair_offsets = _packed_offsets(pair_features, pair_layout, 2, device=device)
    input_precision, native_matmul_state = _resolve_factorized_linear_precisions(dtype)
    if compiling:
        for values, dimensions in zip((pair_values, token_values), packed_dims, strict=True):
            for axis in range(dimensions, values.dim()):
                torch._dynamo.mark_static(values, axis)
        if not has_free_unbacked_symbols(weight):
            torch._dynamo.mark_static(weight, 0)
            torch._dynamo.mark_static(weight, 1)
    eager_plan: _EagerPlan | None = None
    if is_tracing(pair_values):
        supported = _triton.supports_segmented_factorized_linear(
            pair_values,
            token_values,
            weight,
            bias,
            device_token_offsets,
            device_pair_offsets,
            pair_prefix_size,
            input_precision,
            defer_layout=defer_layout,
        )
    else:
        eager_plan = _triton.prepare_eager_segmented_factorized_linear(
            pair_values,
            token_values,
            weight,
            bias,
            device_token_offsets,
            device_pair_offsets,
            pair_prefix_size,
            input_precision,
        )
        supported = eager_plan is not None
    if not supported:
        raise unsupported(
            "factorized_linear",
            "requires canonical packed square CUDA NestedTensor pair elements and matching token elements, "
            "float16/bfloat16/float32 contiguous values and parameters sharing one prepared dtype, and "
            "launchable segmented projection and deterministic reduction plans",
            pair=describe_tensor(pair_values),
            token=describe_tensor(token_values),
            weight=describe_tensor(weight),
            bias=describe_tensor(bias),
        )
    pair_axes = pair_layout.axes if defer_layout else ()
    token_axes = token_layout.axes if defer_layout else ()
    output_values = _segmented_forward(
        pair_features.values() if pair_axes else pair_values,
        token_features.values() if token_axes else token_values,
        weight,
        bias,
        device_token_offsets,
        device_pair_offsets,
        pair_prefix_size,
        input_precision,
        native_matmul_state,
        eager_plan,
        prepared_dtype=dtype if defer_layout else None,
        packed_dims=packed_dims,
        reverse_tokens=defer_layout and pair_layout.reversed_tokens,
        pair_axes=pair_axes,
        token_axes=token_axes,
    )
    return _wrap_result(pair_features, pair_values.shape[-1], pair_layout, output_values)


def _rectangular_nested_forward(
    pair_features: NestedTensor,
    pair_values: Tensor,
    token_values: Tensor,
    pair_layout: _PackedLayout,
    token_layout: _PackedLayout,
    weight: Tensor,
    bias: Tensor | None,
    pair_prefix_size: int,
    dtype: torch.dtype,
) -> NestedTensor:
    assert pair_layout.tokens is not None
    tokens = pair_layout.tokens
    prefix_rank = pair_values.dim() - len(pair_layout.packed_shape) - 1
    if pair_layout.packed_tokens:
        samples = pair_features.ragged_level_offsets(-1).shape[0] - 1
        dense_pair = pair_values.unflatten(0, (samples, tokens))
    else:
        dense_pair = pair_values
    if token_layout.tokens is None:
        dense_token = token_values.unflatten(0, (dense_pair.shape[0], tokens))
    else:
        dense_token = token_values

    if pair_layout.reversed_tokens:
        dense_pair = dense_pair.transpose(1, 2)
    if prefix_rank > 0:
        dense_pair = dense_pair.permute(0, *range(3, 3 + prefix_rank), 1, 2, 3 + prefix_rank)
        dense_token = dense_token.permute(0, *range(2, 2 + prefix_rank), 1, 2 + prefix_rank)

    if _defer_factorized_layout(dense_pair):
        dense_out = _fused_forward(dense_pair, dense_token, weight, bias, pair_prefix_size, prepared_dtype=dtype)
    else:
        dense_operands = (dense_pair, dense_token, weight) if bias is None else (dense_pair, dense_token, weight, bias)
        prepared = tuple(_prepare_factorized_linear_operand(tensor, dtype) for tensor in dense_operands)
        dense_out = _fused_forward(
            prepared[0],
            prepared[1],
            prepared[2],
            None if bias is None else prepared[3],
            pair_prefix_size,
        )

    if prefix_rank > 0:
        dense_out = dense_out.permute(0, 1 + prefix_rank, 2 + prefix_rank, *range(1, 1 + prefix_rank), 3 + prefix_rank)
    if pair_layout.reversed_tokens:
        dense_out = dense_out.transpose(1, 2)
    flat_out = dense_out.flatten(0, 2)
    return _wrap_result(pair_features, pair_values.shape[-1], pair_layout, flat_out)


class _PackedLayout(NamedTuple):
    axes: tuple[int, ...]
    restore_axes: tuple[int, ...]
    packed_shape: torch.Size
    packed_tokens: int
    tokens: int | None
    reversed_tokens: bool


def _packed_values(
    value: NestedTensor, token_axes: tuple[int, ...], tail: tuple[int, ...], prefix: tuple[int, ...]
) -> tuple[Tensor, _PackedLayout]:
    values = value.values()
    ragged = value.ragged_dims
    order = value.packed_dim_order
    if is_compiling():
        for axis in (*ragged, *order):
            comptime.force_static(axis)
    if prefix:
        if ragged[: len(prefix)] != prefix:
            raise unsupported("factorized_linear", "packed prefix axes must precede the packed token axes")
        ragged = ragged[len(prefix) :]
    if not ragged:
        static_tokens = token_axes
    elif ragged == token_axes or ragged == token_axes[::-1]:
        static_tokens = ()
    elif ragged == token_axes[:1]:
        static_tokens = token_axes[1:]
    elif ragged == token_axes[-1:]:
        static_tokens = token_axes[:-1]
    else:
        raise unsupported("factorized_linear", "expected packed token axes after any ragged prefix", ragged_dims=ragged)
    source_static = order[len(value.ragged_dims) :]
    target_static = (*static_tokens, *tail)
    packed_rank = 1 + len(static_tokens)
    if values.ndim != 1 + len(source_static):
        raise ValueError("factorized_linear nested values must retain their static axes")
    axes: tuple[int, ...] = ()
    restore_axes: tuple[int, ...] = ()
    if source_static != target_static:
        axes = (0, *(source_static.index(axis) + 1 for axis in target_static))
        values = values.permute(axes)
        restore_axes = tuple(axes.index(axis) for axis in range(len(axes)))
    packed_shape = values.shape[:packed_rank] if static_tokens else torch.Size()
    tokens = None
    if static_tokens:
        tokens = packed_shape[1]
        if len(static_tokens) == 2:
            require_shape(tokens == packed_shape[2], "factorized_linear nested pair elements must be square")
    reversed_tokens = len(token_axes) == 2 and (*ragged, *static_tokens) == token_axes[::-1]
    return values, _PackedLayout(axes, restore_axes, packed_shape, len(ragged), tokens, reversed_tokens)


def _packed_value_shape(values: Tensor, layout: _PackedLayout) -> tuple[int, ...]:
    if layout.tokens is None:
        return tuple(values.shape)
    return (prod(layout.packed_shape), *values.shape[len(layout.packed_shape) :])


def _flatten_packed_values(values: Tensor, layout: _PackedLayout) -> Tensor:
    return values if layout.tokens is None else values.flatten(0, len(layout.packed_shape) - 1)


def _packed_offsets(
    value: NestedTensor, layout: _PackedLayout, axis_count: int, *, device: torch.device | None = None
) -> Tensor:
    # Each packed prefix entry is an independent projection. Count only
    # the token axes when converting its row boundaries to cell boundaries.
    if not layout.packed_tokens:
        assert layout.tokens is not None
        groups = torch.arange(layout.packed_shape[0] + 1, dtype=torch.int64, device=device or "cpu")
        return groups * layout.tokens**axis_count
    if layout.packed_tokens == axis_count == len(value.ragged_dims):
        return value.packed_offsets(device=device, dtype=torch.int64)
    rows = value.ragged_level_offsets(-layout.packed_tokens, device=device, dtype=torch.int64)
    if axis_count == 1:
        return rows
    if layout.tokens is not None:
        return rows * layout.tokens
    return value.ragged_level_offsets(-1, device=device, dtype=torch.int64).index_select(0, rows)


def _wrap_result(reference: NestedTensor, width: int, layout: _PackedLayout, values: Tensor) -> NestedTensor:
    output_width = values.shape[-1]
    if layout.tokens is not None:
        values = values.unflatten(0, layout.packed_shape)
    if layout.restore_axes:
        values = values.permute(layout.restore_axes)
    if statically_known_true(output_width == width):
        return reference.packed_like(values)
    return wrap_nested_channels(reference, values)


def _canonical_nested_inputs(
    pair: NestedTensor,
    token: NestedTensor,
    weight: Tensor,
    bias: Tensor | None,
    pair_prefix_size: int,
) -> tuple[Tensor, Tensor, _PackedLayout, _PackedLayout]:
    prefix_rank = pair.dim() - 4
    if prefix_rank < 0:
        raise ValueError("factorized_linear nested pair elements must have shape (*prefix, N_i, N_i, P)")
    if token.dim() != pair.dim() - 1:
        raise ValueError("factorized_linear nested token elements must have shape (*prefix, N_i, T)")
    prefix = tuple(axis for axis in pair.ragged_dims if axis < prefix_rank)
    if prefix != tuple(axis for axis in token.ragged_dims if axis < prefix_rank):
        raise ValueError("factorized_linear pair and token features must pack the same prefix axes")
    static = tuple(axis for axis in range(prefix_rank) if all(axis != packed for packed in prefix))
    pair_values, pair_layout = _packed_values(
        pair,
        (prefix_rank, prefix_rank + 1),
        (*static, prefix_rank + 2),
        prefix,
    )
    token_values, token_layout = _packed_values(
        token,
        (prefix_rank,),
        (*static, prefix_rank + 1),
        prefix,
    )
    pair_shape = _packed_value_shape(pair_values, pair_layout)
    token_shape = _packed_value_shape(token_values, token_layout)
    for pair_size, token_size in zip(pair_shape[1:-1], token_shape[1:-1], strict=True):
        require_shape(pair_size == token_size, "factorized_linear pair and token static prefixes must match")
    if weight.dim() != 2:
        raise ValueError("weight must have shape (C, P + 2 * T)")
    pair_size = pair_values.shape[-1]
    token_size = token_values.shape[-1]
    expected_weight_size = pair_size + 2 * token_size
    require_shape(weight.shape[1] == expected_weight_size, "weight.shape[1] must equal P + 2 * T")
    require_shape(pair_prefix_size >= 0, "pair_prefix_size must be between 0 and P")
    require_shape(pair_prefix_size <= pair_size, "pair_prefix_size must be between 0 and P")
    if bias is not None:
        require_shape_match(bias.shape, (weight.shape[0],), "bias must have shape (C,)")

    geometry = (
        pair.element_sizes(dtype=torch.int64),
        token.element_sizes(dtype=torch.int64),
        _packed_offsets(pair, pair_layout, 1),
        _packed_offsets(pair, pair_layout, 2),
        pair_shape[0],
        _packed_offsets(token, token_layout, 1),
        token_shape[0],
    )
    if is_tracing(pair_values):
        validation = _canonicalize_factorized_linear_nested_metadata(*geometry)
        if is_compiling():
            torch._assert_async(validation, "factorized_linear nested metadata validation failed")
    else:
        _validate_factorized_linear_nested_metadata(*geometry)
    return pair_values, token_values, pair_layout, token_layout
