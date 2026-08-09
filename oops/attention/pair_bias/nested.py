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

import torch
from danling.tensors import NestedTensor
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import guard_or_false

from oops.attention.flash import MASK_KEY, MASK_NONE, MASK_PAIR
from oops.runtime import describe_tensor, expand_to_shape, is_compiling, require_shape, require_shape_match, unsupported
from oops.runtime.nested import rectangular_packed_values, rectangular_values

from . import triton as _triton
from .bias_layout import _canonical_nested_pair_bias
from .dense import _pair_bias_attention_dense, _zero_attention_values
from .mask_layout import _resolve_packed_mask_layout
from .packed import (
    _grouped_attention_metadata,
    _nested_attention_metadata,
    _pair_bias_attention_sample_tables,
    _rectangular_attention_values,
    _shape_only_attention_view,
    _wrap_rectangular_attention_values,
)
from .prefix_layout import (
    PrefixedAttentionOperand,
    _flatten_attention_groups,
    _prefixed_bias_layout,
    _prefixed_mask_layout,
    _restore_attention_groups,
)

_PrimalValidator = Callable[[Tensor, Tensor, Tensor, Tensor | None], None]


def _pair_bias_attention_rectangular(
    query: NestedTensor,
    key: NestedTensor,
    value: NestedTensor,
    mask: NestedTensor | None,
    pair_bias: NestedTensor | None,
    scale: float | None,
    *,
    validate_primals: _PrimalValidator | None,
    skip_values: bool,
) -> NestedTensor:
    q = rectangular_values(query)
    k = q if key is query else rectangular_values(key)
    v = q if value is query else k if value is key else rectangular_values(value)
    keep = None if mask is None else rectangular_values(mask)
    bias = None if pair_bias is None else rectangular_values(pair_bias)
    if q.dim() >= 5:
        if keep is not None and keep.dim() == q.dim() - 3:
            keep = keep.unsqueeze(-2)
        if bias is not None and bias.dim() == q.dim() - 1:
            shared = all(
                guard_or_false((size == 1) | (size == extent))
                for size, extent in zip(bias.shape[1:-3], q.shape[1:-4], strict=True)
            )
            bias = bias.unsqueeze(-4 if shared else 1)
        if bias is not None and q.dim() > 5 and bias.dim() == q.dim():
            bias = expand_to_shape(
                bias, (*q.shape[:-4], *bias.shape[-4:]), "pair_bias_attention bias prefix must match Q/K or broadcast"
            )
    elif q.dim() == 4 and keep is not None and keep.dim() == 3 and guard_or_false(keep.shape[-2] != q.shape[-2]):
        # Expand the unambiguous (H, K) shorthand to (H, 1, K) for dense attention.
        keep = keep.unsqueeze(-2)
    if validate_primals is not None:
        validate_primals(q, k, v, bias)
    output = _pair_bias_attention_dense(q, k, v, keep, bias, scale, skip_values=skip_values)
    return query.packed_like(rectangular_packed_values(query, output))


def _pair_bias_attention_nested_prefix(
    query: NestedTensor,
    key: NestedTensor,
    value: NestedTensor,
    mask: NestedTensor | None,
    pair_bias: NestedTensor | None,
    scale: float | None,
    *,
    validate_primals: _PrimalValidator | None,
    skip_values: bool,
) -> NestedTensor:
    if key.ndim != query.ndim or value.ndim != query.ndim:
        raise ValueError("pair_bias_attention query, key and value must share their group prefix")
    group_rank = query.ndim - 4
    group_axis = group_rank - 1
    ragged_groups = any(axis == group_axis for axis in query.ragged_dims)
    prefix_rank = group_axis if ragged_groups else group_rank
    group_order = tuple(axis for axis in query.packed_dim_order if axis < prefix_rank)
    q, k, v = (
        _flatten_attention_groups(operand, group_order, ragged_groups, prepare_values=not skip_values)
        for operand in (query, key, value)
    )
    groups = q.packed_shape[1 : prefix_rank + 1]
    require_shape_match(
        k.packed_shape[1 : prefix_rank + 1], groups, "pair_bias_attention query and key prefixes must match"
    )
    require_shape_match(
        v.packed_shape[1 : prefix_rank + 1], groups, "pair_bias_attention query and value prefixes must match"
    )
    if ragged_groups:
        group_order = (group_axis, *group_order)
    return _pair_bias_attention_nested(
        query,
        key,
        value,
        mask,
        pair_bias,
        scale,
        validate_primals=validate_primals,
        prefixed=(q, k, v),
        prefixed_ragged_groups=ragged_groups,
        skip_values=skip_values,
        indexed_mask=_prefixed_mask_layout(query, key, mask, group_order, q.values.shape[1], ragged_groups),
        indexed_bias=_prefixed_bias_layout(
            query, key, pair_bias, group_order, q.values.shape[1], ragged_groups, prepare_values=not skip_values
        ),
    )


def _pair_bias_attention_nested(
    query: NestedTensor,
    key: NestedTensor,
    value: NestedTensor,
    mask: NestedTensor | None,
    pair_bias: NestedTensor | None,
    scale: float | None,
    *,
    validate_primals: _PrimalValidator | None,
    indexed_mask: tuple[Tensor, Tensor, int] | None = None,
    indexed_bias: tuple[Tensor, Tensor] | None = None,
    prefixed: tuple[PrefixedAttentionOperand, PrefixedAttentionOperand, PrefixedAttentionOperand] | None = None,
    prefixed_ragged_groups: bool = False,
    skip_values: bool = False,
) -> NestedTensor:
    if prefixed is None:
        query_values, query_offsets, implicit_group, packed_groups, packed_layout = _canonical_nested_qkv(
            "query", query, prepare_values=not skip_values
        )
        key_values, key_offsets, key_implicit_group, key_packed_groups, key_packed_layout = _canonical_nested_qkv(
            "key", key, prepare_values=not skip_values
        )
        value_values, value_offsets, value_implicit_group, value_packed_groups, value_packed_layout = (
            _canonical_nested_qkv("value", value, prepare_values=not skip_values)
        )
        if (key_implicit_group, key_packed_groups) != (implicit_group, packed_groups) or (
            value_implicit_group,
            value_packed_groups,
        ) != (implicit_group, packed_groups):
            raise ValueError("pair_bias_attention nested Q/K/V must share their group packing")
    else:
        q, k, v = prefixed
        query_values, key_values, value_values = q.values, k.values, v.values
        query_offsets, key_offsets, value_offsets = q.offsets, k.offsets, v.offsets
        implicit_group = False
        packed_groups = prefixed_ragged_groups
        packed_layout, key_packed_layout, value_packed_layout = q.packed_layout, k.packed_layout, v.packed_layout
    if validate_primals is not None:
        validate_primals(
            query_values,
            key_values,
            value_values,
            None if pair_bias is None else pair_bias.values(),
        )
    tail = 2 if packed_groups else 1
    require_shape_match(
        key_values.shape[tail:],
        query_values.shape[tail:],
        "pair_bias_attention nested Q/K/V must share group counts, heads, and channels",
    )
    require_shape_match(
        value_values.shape[tail:],
        query_values.shape[tail:],
        "pair_bias_attention nested Q/K/V must share group counts, heads, and channels",
    )
    if indexed_mask is None and mask is not None and prefixed is None:
        indexed_mask = _resolve_packed_mask_layout(query, key, mask, query_values.shape[2])
    mask_table = None
    if mask is None or indexed_mask is not None:
        mask_values, mask_table, mask_kind = (None, None, MASK_NONE) if indexed_mask is None else indexed_mask
        mask_rows = mask_inner = mask_packed = None
        mask_groups = 0
        mask_total_cells = 0
        derived_mask_offsets = False
    else:
        (
            mask_values,
            mask_rows,
            mask_inner,
            mask_packed,
            mask_kind,
            mask_groups,
            derived_mask_offsets,
        ) = _canonical_nested_mask(mask, implicit_group, prepare_values=not skip_values)
        mask_total_cells = mask_values.shape[0] * mask_values.shape[1]
        require_shape(
            (mask_values.shape[2] == 1) | (mask_values.shape[2] == query_values.shape[2]),
            "pair_bias_attention nested mask head axis must be 1 or H",
        )

    bias_values: Tensor | None
    bias_table: Tensor | None
    if indexed_bias is not None:
        bias_values, bias_table = indexed_bias
    elif pair_bias is None:
        bias_values = bias_table = None
    else:
        bias_values, bias_table = _canonical_nested_pair_bias(query, key, pair_bias, prepare_values=not skip_values)
    bias_groups, bias_heads = (0, 0) if bias_values is None else bias_values.shape[1:]

    if packed_layout == 2:
        query_offsets = query_offsets * query_values.shape[1]
    if key_packed_layout == 2:
        key_offsets = key_offsets * key_values.shape[1]
    if value_packed_layout == 2:
        value_offsets = value_offsets * value_values.shape[1]
    device = query_values.device
    compiling = is_compiling()
    if packed_groups:
        # Each operand occupies two bits of the sample table's packing field.
        query_table = _grouped_attention_metadata(
            query.element_sizes(dtype=torch.int64),
            query_offsets,
            query_values.shape[0] * query_values.shape[1],
            key.element_sizes(dtype=torch.int64),
            key_offsets,
            key_values.shape[0] * key_values.shape[1],
            value.element_sizes(dtype=torch.int64),
            value_offsets,
            value_values.shape[0] * value_values.shape[1],
            query_values.shape[2],
            mask_rows,
            mask_inner,
            mask_packed,
            mask_kind if mask_table is None else MASK_NONE,
            mask_total_cells,
            mask_groups,
            packed_layout | (key_packed_layout << 2) | (value_packed_layout << 4),
            query_values.shape[1] if prefixed_ragged_groups else None,
        )
    else:
        validation = _nested_attention_metadata(
            query_offsets,
            query_values.shape[0],
            key_offsets,
            key_values.shape[0],
            value_offsets,
            value_values.shape[0],
            query_values.shape[1],
            mask_rows,
            mask_inner,
            mask_packed,
            mask_kind if mask_table is None else MASK_NONE,
            mask_total_cells,
            mask_groups,
        )
        if compiling:
            torch._assert_async(validation, "pair_bias_attention packed geometry validation failed")

        query_table = query_offsets
    query_reference = None if packed_groups or query.ragged_dims == () else query
    key_reference = None if prefixed_ragged_groups or key_packed_layout == 2 or key.ragged_dims == () else key
    mask_offsets: tuple[Tensor, NestedTensor | None] | None = None
    if mask_table is not None:
        mask_offsets = mask_table, None
    elif mask is not None and mask_packed is not None:
        mask_offsets = mask_packed, None if derived_mask_offsets else mask
    bias_offsets: tuple[Tensor, NestedTensor | None] | None = None
    if bias_table is not None:
        bias_offsets = bias_table, None
    elif pair_bias is not None:
        bias_offsets = pair_bias.packed_offsets(dtype=torch.int64), pair_bias
    query_sample_offsets, key_sample_offsets, mask_sample_offsets, bias_sample_offsets = (
        _pair_bias_attention_sample_tables(
            (query_table, query_reference),
            (key_offsets, key_reference),
            mask_offsets,
            bias_offsets,
            device,
            prepare_values=not skip_values,
        )
    )
    unused_offsets = key_sample_offsets if packed_groups else query_sample_offsets
    mask_sample_offsets = unused_offsets if mask_sample_offsets is None else mask_sample_offsets
    bias_sample_offsets = unused_offsets if bias_sample_offsets is None else bias_sample_offsets
    if not _triton.supports_segmented_pair_bias_attention(
        query_values,
        key_values,
        value_values,
        mask_values,
        bias_values,
        query_sample_offsets,
        key_sample_offsets,
        mask_sample_offsets,
        bias_sample_offsets,
        mask_groups=mask_groups,
        bias_groups=bias_groups,
        bias_heads=bias_heads,
        validate_only=skip_values,
    ):
        raise unsupported(
            "pair_bias_attention",
            "requires CUDA float16/bfloat16/float32 supported packed NestedTensor Q/K/V with "
            "a launchable head size, a matching bool key/pair mask, and "
            "pair bias in the Q/K/V dtype or float32",
            query=describe_tensor(query_values),
            key=describe_tensor(key_values),
            value=describe_tensor(value_values),
            mask=describe_tensor(mask_values),
            pair_bias=describe_tensor(bias_values),
        )
    output_values = _triton.triton_segmented_pair_bias_attention(
        query_values,
        key_values,
        value_values,
        mask_values,
        bias_values,
        query_sample_offsets,
        key_sample_offsets,
        mask_sample_offsets,
        bias_sample_offsets,
        mask_kind=mask_kind,
        mask_groups=mask_groups,
        bias_groups=bias_groups,
        bias_heads=bias_heads,
        scale=scale,
        validate_only=skip_values,
    )
    if skip_values:
        if compiling:
            torch._assert_async(output_values, "pair_bias_attention packed validation failed")
        output_values = _zero_attention_values(
            query_values,
            query.values(),
            key.values(),
            value.values(),
            None if pair_bias is None else pair_bias.values(),
        )
    if prefixed is not None:
        return _restore_attention_groups(query, output_values, prefixed[0])
    if query.ragged_dims == ():
        return _wrap_rectangular_attention_values(query, output_values)
    if packed_layout == 2:
        if query.packed_dim_order == (0, 1, 2, 3):
            output_values = output_values.transpose(1, 2)
    elif implicit_group or packed_groups:
        output_values = output_values.squeeze(1)
    return query.packed_like(output_values)


def _canonical_nested_qkv(
    operand: str, nested: NestedTensor, *, prepare_values: bool
) -> tuple[Tensor, Tensor, bool, bool, int]:
    rank, ragged, order = nested.ndim, nested.ragged_dims, nested.packed_dim_order
    if (rank == 4 or rank == 5) and ragged == ():
        values, implicit_group, offsets = _rectangular_attention_values(nested, prepare_values=prepare_values)
        return values, offsets, implicit_group, False, 0
    if rank == 4 and ragged == (1,) and order == (1, 0, 2):
        implicit_group, packed_groups, packed_layout = True, False, 0
    elif rank == 5 and ragged == (2,) and order == (2, 0, 1, 3):
        implicit_group, packed_groups, packed_layout = False, False, 0
    elif rank == 5 and ragged == (0, 2) and order == (0, 2, 1, 3):
        implicit_group, packed_groups, packed_layout = False, True, 0
    elif rank == 5 and ragged == (2, 0) and order == (2, 0, 1, 3):
        implicit_group, packed_groups, packed_layout = False, True, 1
    elif rank == 5 and ragged == (0,) and order in ((0, 1, 2, 3), (0, 2, 1, 3)):
        implicit_group, packed_groups, packed_layout = False, True, 2
    else:
        raise unsupported(
            "pair_bias_attention",
            f"requires nested {operand} with (H, Q_i, D) or (S_i, H, Q_i, D) elements "
            "and ragged group and/or token axes",
            ragged_dims=ragged,
            packed_dim_order=order,
        )
    values = nested.values()
    if packed_layout == 2:
        if nested.packed_dim_order == (0, 1, 2, 3):
            values = values.transpose(1, 2)
    elif implicit_group or packed_groups:
        if values.dim() != 3:
            raise ValueError(f"pair_bias_attention nested {operand} must retain H and D axes")
        values = values.unsqueeze(1)
    if values.dim() != 4:
        raise ValueError(f"pair_bias_attention nested {operand} must retain group, token, H, and D axes")
    return values, nested.packed_offsets(dtype=torch.int64), implicit_group, packed_groups, packed_layout


def _canonical_nested_mask(
    mask: NestedTensor,
    implicit_query_group: bool,
    *,
    prepare_values: bool,
) -> tuple[Tensor, Tensor, Tensor | None, Tensor, int, int, bool]:
    rank, ragged, order = mask.ndim, mask.ragged_dims, mask.packed_dim_order
    if not ragged and (rank == 2 or (not implicit_query_group and rank == 3)):
        values = rectangular_values(mask)
        if not prepare_values:
            values = _shape_only_attention_view(values)
        if rank == 2:
            values = values.unsqueeze(1)
        rows = mask.packed_offsets(dtype=torch.int64) * values.shape[-1]
        values = values.transpose(1, 2).flatten(0, 1).unsqueeze(-1)
        return values, rows, None, rows, MASK_KEY, values.shape[1], True
    has_heads = False
    has_groups = True
    if rank == 2 and ragged == (0,) and order == (0,):
        mask_kind = MASK_KEY
        rows = mask.ragged_level_offsets(0, dtype=torch.int64)
        inner = None
        has_groups = False
    elif rank == 3 and ragged == (0, 1) and order == (0, 1):
        mask_kind = MASK_PAIR
        rows = mask.ragged_level_offsets(0, dtype=torch.int64)
        inner = mask.ragged_level_offsets(1, dtype=torch.int64)
        has_groups = False
    elif not implicit_query_group and rank == 3 and ragged == (1,) and order == (1, 0):
        mask_kind = MASK_KEY
        rows = mask.ragged_level_offsets(0, dtype=torch.int64)
        inner = None
    elif rank == 4 and ragged == (1, 2) and order == (1, 2, 0):
        mask_kind = MASK_PAIR
        rows = mask.ragged_level_offsets(0, dtype=torch.int64)
        inner = mask.ragged_level_offsets(1, dtype=torch.int64)
        has_groups, has_heads = not implicit_query_group, implicit_query_group
    elif rank == 5 and ragged == (2, 3) and order == (2, 3, 0, 1):
        mask_kind = MASK_PAIR
        rows = mask.ragged_level_offsets(0, dtype=torch.int64)
        inner = mask.ragged_level_offsets(1, dtype=torch.int64)
        has_heads = True
    else:
        raise unsupported(
            "pair_bias_attention",
            "requires a key/pair mask with an implicit unit sample axis or a uniformly shared/full "
            "explicit sample axis",
            ragged_dims=ragged,
            packed_dim_order=order,
        )
    values = mask.values()
    if values.dim() != 1 + has_groups + has_heads:
        raise ValueError("pair_bias_attention packed mask must preserve its static group and head axes")
    if not has_groups:
        values = values.unsqueeze(1)
    if not has_heads:
        values = values.unsqueeze(2)
    return values, rows, inner, mask.packed_offsets(dtype=torch.int64), mask_kind, values.shape[1], False
