# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from math import prod

import torch
from danling.tensors import NestedTensor
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    HALF_DTYPES,
    describe_tensor,
    flatten_cuda_operand,
    is_compiling,
    needs_grad,
    require_no_forward_mode,
    require_shape,
    require_shape_match,
    unsupported,
)
from oops.runtime.nested import (
    flatten_packed_prefix,
    flatten_pair_mask,
    packed_pair_prefix,
    packed_tail_values,
    rectangular_packed_values,
    rectangular_values,
    require_matching_axes,
)

from . import triton as _triton
from .dense import _triangle_attention_dense
from .packed import (
    _OPERATOR,
    _compiled_cuda,
    _pack_operand,
    _require_bool_mask,
    _sample_table,
    _triangle_attention_bias_prefix,
    _triangle_attention_bias_query_major,
)


def _triangle_attention_nested(
    query: NestedTensor,
    key: NestedTensor,
    value: NestedTensor,
    mask: NestedTensor | None,
    triangle_bias: NestedTensor | None,
    scale: float | None,
) -> NestedTensor:
    if all(operand.ragged_dims == () for operand in (query, key, value, mask, triangle_bias) if operand is not None):
        return _rectangular(query, key, value, mask, triangle_bias, scale)
    reference = query
    levels = packed_pair_prefix(query, query.dim() - 5)
    if levels:
        prefix_sizes = query.element_sizes()[:, :levels]
        for operand in (key, value, triangle_bias):
            if operand is not None:
                require_matching_axes(
                    prefix_sizes, operand.element_sizes()[:, :levels], "triangle_attention packed prefixes must match"
                )
        query, key, value = (flatten_packed_prefix(item, levels) for item in (query, key, value))
        if mask is not None:
            mask = flatten_pair_mask(mask, reference, query, levels, 2)
        if triangle_bias is not None:
            triangle_bias = flatten_packed_prefix(triangle_bias, levels)
    query_values, transposed, restore = _canonical_nested_qkv("query", query)
    key_values, key_transposed, _ = _canonical_nested_qkv("key", key)
    value_values, value_transposed, _ = _canonical_nested_qkv("value", value)
    require_no_forward_mode(
        _OPERATOR,
        query_values,
        key_values,
        value_values,
        None if triangle_bias is None else triangle_bias.values(),
    )
    message = "triangle_attention nested query, key, and value must share static prefix, num_heads, and head_size"
    for operand in (key_values, value_values):
        require_shape_match(operand.shape[1:], query_values.shape[1:], message)
    if key_transposed != transposed or value_transposed != transposed:
        raise ValueError("triangle_attention nested query, key, and value must share packed pair-axis orientation")

    prefix_shape = query_values.shape[1:-2]
    num_prefixes = prod(prefix_shape)
    empty = statically_known_true(query_values.numel() == 0)
    num_heads, head_size = query_values.shape[-2:]
    query_total_cells = query_values.shape[0]
    key_total_cells = key_values.shape[0]
    value_total_cells = value_values.shape[0]

    mask_values: Tensor | None
    if mask is None:
        mask_values = None
        mask_rows = mask_packed = None
        mask_total_cells = 0
        mask_transposed = False
    else:
        mask_values, mask_transposed = _canonical_nested_mask(mask, prefix_shape)
        mask_row_dim = -2 if mask.batch_first or mask.dim() > 3 else 0
        query_row_dim = -4 if query.batch_first or query.dim() > 5 else 0
        require_shape(
            mask.shape[mask_row_dim] == query.shape[query_row_dim], "triangle_attention nested rows must match"
        )
        require_shape(mask.shape[-1] == query.shape[-3], "triangle_attention nested columns must match")
        mask_total_cells = mask_values.shape[0]
        mask_rows, mask_packed = _pair_offsets(mask, 0)

    bias_values: Tensor | None
    bias_owner = None
    if triangle_bias is None:
        bias_values = None
        bias_groups = bias_packed = None
        bias_mode = 0
        bias_total_values = 0
        bias_transposed = False
    else:
        bias_values, bias_groups, bias_packed, bias_mode, bias_transposed, bias_owner = _canonical_nested_triangle_bias(
            triangle_bias, num_heads, prefix_shape, query.shape[-3], not empty
        )
        bias_total_values = bias_values.shape[0]
        if not empty and bias_transposed:
            bias_values = _triangle_attention_bias_query_major(
                flatten_cuda_operand(bias_values, 1, -1),
                bias_groups,
                bias_packed,
                _pair_offsets(query, 2)[0],
            ).view(-1)
            if bias_owner is not None:
                bias_owner = _triangle_attention_bias_query_major(
                    flatten_cuda_operand(bias_owner, 1, -1),
                    bias_groups,
                    bias_packed,
                    _pair_offsets(query, 2)[0],
                ).view(*bias_owner.shape[1:], bias_total_values)
        elif not empty:
            bias_values = _pack_operand(bias_values.movedim(0, -1)).view(-1)
            if bias_owner is not None:
                bias_owner = bias_owner.movedim(0, -1)
        if bias_owner is not None:
            bias_values = bias_values.view(*prefix_shape, num_heads, bias_total_values)

    query_values, key_values, value_values = (
        flatten_cuda_operand(tensor, 0, len(prefix_shape)) for tensor in (query_values, key_values, value_values)
    )
    device = query_values.device
    query_rows, query_packed = _pair_offsets(query, 2)
    sample_table = _sample_table(
        query_rows,
        query_packed,
        query_total_cells,
        *_pair_offsets(key, 2),
        key_total_cells,
        *_pair_offsets(value, 2),
        value_total_cells,
        mask_rows,
        mask_packed,
        mask_total_cells,
        bias_groups,
        bias_packed,
        bias_mode,
        bias_total_values,
        num_prefixes=num_prefixes,
        num_heads=num_heads,
        device=device,
    )
    if is_compiling():
        torch._dynamo.mark_static(query_values, -1)
    query_values, key_values, value_values = (
        _pack_operand(tensor) for tensor in (query_values, key_values, value_values)
    )
    if not _triton.supports_triangle_attention(
        query_values, key_values, value_values, mask_values, bias_values, sample_table
    ):
        raise unsupported(
            _OPERATOR,
            "requires CUDA float16/bfloat16/float32 canonical/transposed packed NestedTensor q/k/v with "
            "a launchable head size, a matching bool nested mask, and independently canonical/transposed "
            "nested triangle bias in the q/k/v dtype or float32",
            query=describe_tensor(query_values),
            key=describe_tensor(key_values),
            value=describe_tensor(value_values),
            mask=describe_tensor(mask_values),
            triangle_bias=describe_tensor(bias_values),
        )
    # The table validates square samples. They all have the maximum side
    # length exactly when they fill the entire batch canvas. Static prefixes
    # interleave cell starts, so they cannot assume aligned row addresses.
    cols = query.shape[-3]
    uniform = statically_known_true(num_prefixes == 1) and statically_known_true(
        query_total_cells == (query_rows.numel() - 1) * cols * cols
    )
    output_values = _triton.triton_triangle_attention(
        query_values,
        key_values,
        value_values,
        mask_values,
        bias_values,
        sample_table,
        uniform_groups=cols if uniform else 0,
        uniform_cols=cols if uniform else 0,
        bias_shared_only=bias_mode == 1,
        qkv_transposed=transposed,
        mask_transposed=mask_transposed,
        scale=scale,
        semantic=is_compiling(),
        bias_owner=bias_owner,
    )
    output = output_values.reshape(query_total_cells, *prefix_shape, num_heads, head_size)
    if query.ragged_dims == ():
        output = output.unflatten(0, _rectangular_pair_dimensions(query, 2)).movedim((1, 2), (-4, -3))
        return reference.packed_like(rectangular_packed_values(query, output))
    return reference.packed_like(output.permute(restore) if restore else output)


def _rectangular(
    query: NestedTensor,
    key: NestedTensor,
    value: NestedTensor,
    mask: NestedTensor | None,
    triangle_bias: NestedTensor | None,
    scale: float | None,
) -> NestedTensor:
    for name, operand in (("query", query), ("key", key), ("value", value)):
        if operand.dim() < 5:
            raise ValueError(f"triangle_attention nested {name} elements must have shape (*prefix, R, C, H, D)")
    if mask is not None and mask.dim() < 3:
        raise ValueError("triangle_attention nested mask elements must have shape (*prefix, R, C)")
    if triangle_bias is not None and triangle_bias.dim() < 5:
        raise ValueError("triangle_attention nested triangle_bias elements must have shape (*prefix, R|1, H, C, C)")
    q, k, v = (rectangular_values(operand) for operand in (query, key, value))
    prefix = q.shape[1:-4]
    keep = None if mask is None else _broadcast_nested_prefix(rectangular_values(mask), prefix, 2)
    bias, bias_owner = None, None
    if triangle_bias is not None:
        values = rectangular_values(triangle_bias)
        if not statically_known_true(q.numel() == 0):
            bias_owner = _prefix_bias_owner(values, prefix, 4)
        bias = _broadcast_nested_prefix(values, prefix, 4)
    output = _triangle_attention_dense(q, k, v, keep, bias, scale, bias_owner=bias_owner)
    return query.packed_like(rectangular_packed_values(query, output))


def _rectangular_pair_dimensions(reference: NestedTensor, tail_rank: int) -> tuple[int, int, int]:
    batch_dim = 0 if reference.batch_first else 1
    shape = reference.shape
    element = (*shape[:batch_dim], *shape[batch_dim + 1 :])
    return shape[batch_dim], element[-tail_rank - 2], element[-tail_rank - 1]


def _pair_offsets(reference: NestedTensor, tail_rank: int) -> tuple[Tensor, Tensor]:
    packed_offsets = reference.packed_offsets(dtype=torch.int64)
    if reference.ragged_dims == ():
        _, rows, cols = _rectangular_pair_dimensions(reference, tail_rank)
        row_offsets = packed_offsets * rows
        return row_offsets, row_offsets * cols
    return reference.ragged_level_offsets(0, dtype=torch.int64), packed_offsets


def _canonical_nested_qkv(operand: str, nested: NestedTensor) -> tuple[Tensor, bool, tuple[int, ...]]:
    if nested.dim() < 5:
        raise ValueError(f"triangle_attention nested {operand} elements must have shape (*prefix, N_i, N_i, H, D)")
    if nested.ragged_dims == ():
        return flatten_cuda_operand(rectangular_values(nested).movedim((-4, -3), (1, 2)), 0, 2), False, ()
    prefix_rank = nested.dim() - 5
    tail = (*range(prefix_rank), prefix_rank + 2, prefix_rank + 3)
    canonical = nested.ragged_dims == (prefix_rank, prefix_rank + 1)
    transposed = nested.ragged_dims == (prefix_rank + 1, prefix_rank)
    if not canonical and not transposed:
        raise unsupported(
            _OPERATOR,
            f"requires explicit canonical or transposed (*prefix, N_i, N_i, H, D) nested {operand} packing",
            ragged_dims=nested.ragged_dims,
            packed_dim_order=nested.packed_dim_order,
        )
    values, restore = packed_tail_values(nested, tail)
    if values.dim() != prefix_rank + 3:
        raise ValueError(f"triangle_attention nested {operand} must retain num_heads and head_size axes")
    return values, transposed, restore


def _checked_nested_prefix(own_prefix: tuple[int, ...], prefix_shape: tuple[int, ...]) -> tuple[int, ...]:
    message = "triangle_attention nested mask and bias static prefixes must broadcast to the query prefix"
    if len(own_prefix) > len(prefix_shape):
        raise ValueError(message)
    aligned_prefix = (1,) * (len(prefix_shape) - len(own_prefix)) + own_prefix
    for size, extent in zip(aligned_prefix, prefix_shape, strict=True):
        require_shape((size == 1) | (size == extent), message)
    return aligned_prefix


def _prefix_bias_owner(values: Tensor, prefix_shape: tuple[int, ...], tail_rank: int) -> Tensor | None:
    if values.dtype not in HALF_DTYPES or not needs_grad(values) or not prefix_shape:
        return None
    own_prefix = values.shape[1:-tail_rank]
    aligned = _checked_nested_prefix(own_prefix, prefix_shape)
    if all(statically_known_true(size == extent) for size, extent in zip(aligned, prefix_shape, strict=True)):
        return None
    for _ in range(len(aligned) - len(own_prefix)):
        values = values.unsqueeze(1)
    return values


def _broadcast_nested_prefix(values: Tensor, prefix_shape: tuple[int, ...], tail_rank: int) -> Tensor:
    own_prefix = values.shape[1 : values.dim() - tail_rank] if tail_rank else values.shape[1:]
    aligned_prefix = _checked_nested_prefix(own_prefix, prefix_shape)
    if (
        tail_rank in (1, 4)
        and _compiled_cuda(values)
        and any(
            not (statically_known_true(size == 1) or statically_known_true(size == extent))
            for size, extent in zip(aligned_prefix, prefix_shape, strict=True)
        )
    ):
        return _triangle_attention_bias_prefix(values, prefix_shape, tail_rank, False)
    tail = values.shape[-tail_rank:] if tail_rank else ()
    for _ in range(len(aligned_prefix) - len(own_prefix)):
        values = values.unsqueeze(1)
    for axis, (size, extent) in enumerate(zip(aligned_prefix, prefix_shape, strict=True), 1):
        if not (statically_known_true(size == 1) or statically_known_true(size == extent)):
            # An unbacked singleton has a different stride from an equal-width prefix.
            indices = torch.arange(extent, device=values.device) % torch.sym_max(size, 1)
            values = values.index_select(axis, indices)
    return values.expand(values.shape[0], *prefix_shape, *tail)


def _canonical_nested_mask(mask: NestedTensor, prefix_shape: tuple[int, ...]) -> tuple[Tensor, bool]:
    if mask.dim() < 3:
        raise ValueError("triangle_attention nested mask elements must have shape (*prefix, N_i, N_i)")
    if mask.ragged_dims == ():
        values = rectangular_values(mask).movedim((-2, -1), (1, 2)).flatten(0, 2)
        _require_bool_mask(values)
        return _broadcast_nested_prefix(values, prefix_shape, 0), False
    prefix_rank = mask.dim() - 3
    tail = tuple(range(prefix_rank))
    canonical = mask.ragged_dims == (prefix_rank, prefix_rank + 1)
    mask_transposed = mask.ragged_dims == (prefix_rank + 1, prefix_rank)
    if not canonical and not mask_transposed:
        raise unsupported(
            _OPERATOR,
            "requires explicit canonical or transposed (*prefix, N_i, N_i) nested mask packing",
            ragged_dims=mask.ragged_dims,
            packed_dim_order=mask.packed_dim_order,
        )
    values, _ = packed_tail_values(mask, tail)
    if values.dim() != prefix_rank + 1:
        raise ValueError("triangle_attention nested mask must have flattened square pair storage")
    _require_bool_mask(values)
    return _broadcast_nested_prefix(values, prefix_shape, 0), mask_transposed


def _canonical_nested_triangle_bias(
    triangle_bias: NestedTensor,
    num_heads: int,
    prefix_shape: tuple[int, ...],
    columns: int,
    has_values: bool,
) -> tuple[Tensor, Tensor | None, Tensor, int, bool, Tensor | None]:
    if triangle_bias.dim() < 5:
        raise ValueError(
            "triangle_attention nested triangle_bias elements must have shape (*prefix, rows|1, H, N_i, N_i)"
        )
    if triangle_bias.ragged_dims == ():
        packed = rectangular_values(triangle_bias)
        groups, heads, query_columns, key_columns = packed.shape[-4:]
        require_shape(heads == num_heads, "triangle_attention triangle_bias heads must match the query")
        require_shape(query_columns == columns, "triangle_attention triangle_bias columns must match the query")
        require_shape(key_columns == columns, "triangle_attention triangle_bias columns must match the query")
        group_offsets = triangle_bias.packed_offsets(dtype=torch.int64) * groups
        pair_offsets = group_offsets * columns * columns
        values = flatten_cuda_operand(packed.movedim((-4, -2, -1), (1, 2, 3)), 0, 3)
        owner = _prefix_bias_owner(values, prefix_shape, 1) if has_values else None
        return _broadcast_nested_prefix(values, prefix_shape, 1), group_offsets, pair_offsets, 2, False, owner
    prefix_rank = triangle_bias.dim() - 5
    ragged_dims, order = triangle_bias.ragged_dims, triangle_bias.packed_dim_order
    static_prefix = tuple(range(prefix_rank))
    shared_tail = (*static_prefix, prefix_rank, prefix_rank + 1)
    full_tail = (*static_prefix, prefix_rank + 1)
    if ragged_dims == (prefix_rank + 2, prefix_rank + 3):
        shared, transposed = True, False
    elif ragged_dims == (prefix_rank + 3, prefix_rank + 2):
        shared, transposed = True, True
    elif ragged_dims == (prefix_rank, prefix_rank + 2, prefix_rank + 3):
        shared, transposed = False, False
    elif ragged_dims == (prefix_rank, prefix_rank + 3, prefix_rank + 2):
        shared, transposed = False, True
    else:
        raise unsupported(
            _OPERATOR,
            "requires shared/full nested triangle_bias with canonical or transposed ragged pair axes",
            ragged_dims=ragged_dims,
            packed_dim_order=order,
        )
    packed, _ = packed_tail_values(triangle_bias, shared_tail if shared else full_tail)
    unresolved_group = shared and not statically_known_true(packed.shape[-2] == 1)
    if shared and statically_known_true(packed.shape[-2] != 1):
        raise ValueError("triangle_attention row-shared nested triangle_bias must have a unit group axis")
    bias_groups = None if shared else triangle_bias.ragged_level_offsets(0, dtype=torch.int64)
    if statically_known_true(packed.shape[-1] != num_heads):
        raise unsupported(
            _OPERATOR,
            "requires packed triangle_bias num_heads matching q/k/v",
            triangle_bias=describe_tensor(packed),
            num_heads=num_heads,
        )
    require_shape(
        packed.shape[-1] == num_heads, "triangle_attention requires packed triangle_bias num_heads matching q/k/v"
    )
    if unresolved_group:
        _checked_nested_prefix(packed.shape[1:-2], prefix_shape)
        values = _triangle_attention_bias_prefix(packed, prefix_shape, 1, True)
        owner = _prefix_bias_owner(packed, prefix_shape, 2) if has_values else None
        if owner is not None:
            owner = _triangle_attention_bias_prefix(owner, owner.shape[1:-2], 1, True)
    else:
        compact = packed.squeeze(-2) if shared else packed
        owner = _prefix_bias_owner(compact, prefix_shape, 1) if has_values else None
        values = _broadcast_nested_prefix(compact, prefix_shape, 1)
    return (
        values,
        bias_groups,
        triangle_bias.packed_offsets(dtype=torch.int64),
        1 if shared else 2,
        transposed,
        owner,
    )
