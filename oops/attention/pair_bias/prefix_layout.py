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

from typing import NamedTuple

import torch
from danling.tensors import NestedTensor
from torch import Tensor
from torch._prims_common import is_contiguous, make_contiguous_strides_for
from torch.utils._python_dispatch import is_in_torch_dispatch_mode

from oops.attention.flash import MASK_KEY, MASK_PAIR, pair_mask_kind
from oops.runtime import (
    copy_cuda_operand,
    expand_to_shape,
    flatten_cuda_operand,
    functorch_transforms_active,
    is_compiling,
    is_tracing,
    require_shape,
)

from .packed import _cached_pair_bias_metadata, _metadata_cache_key, _shape_only_attention_view


def _validate_prefixed_dense_attention(
    query: Tensor, key: Tensor, mask: Tensor | None, pair_bias: Tensor | None
) -> tuple[int, bool]:
    batch_prefix = query.shape[:-4]
    groups = query.shape[-4]
    mask_kind = pair_mask_kind(query, mask)
    mask_has_heads = mask is not None and mask.dim() == query.dim()
    if mask is not None:
        if mask_kind == MASK_KEY:
            mask_prefix, mask_groups = mask.shape[:-2], mask.shape[-2]
        elif mask_kind == MASK_PAIR:
            mask_prefix, mask_groups = (
                (mask.shape[:-4], mask.shape[-4]) if mask_has_heads else (mask.shape[:-3], mask.shape[-3])
            )
            require_shape(
                (mask.shape[-2] == 1) | (mask.shape[-2] == query.shape[-2]),
                "pair_bias_attention mask query axis must be 1 or Q",
            )
        else:
            raise ValueError("pair_bias_attention mask must be a key or pair keep-mask")
        for size, extent in zip(mask_prefix, batch_prefix, strict=True):
            require_shape((size == 1) | (size == extent), "pair_bias_attention mask prefix must match Q/K or broadcast")
        require_shape((mask_groups == 1) | (mask_groups == groups), "pair_bias_attention mask groups must be 1 or S")
        require_shape(mask.shape[-1] == key.shape[-2], "pair_bias_attention mask keys must match K")
    if pair_bias is not None:
        if pair_bias.dim() != query.dim():
            raise ValueError("pair_bias_attention bias rank must match Q/K")
        for size, extent in zip(pair_bias.shape[:-4], batch_prefix, strict=True):
            require_shape(size == extent, "pair_bias_attention bias prefix must match Q/K")
        for size, extent in zip(pair_bias.shape[-4:], query.shape[-4:-1] + (key.shape[-2],), strict=True):
            require_shape((size == 1) | (size == extent), "pair_bias_attention bias axes must match Q/K or broadcast")
    return mask_kind, mask_has_heads


def _prepare_prefixed_dense_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    pair_bias: Tensor | None,
    *,
    prepare_values: bool = True,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None, Tensor | None]:
    mask_kind, mask_has_heads = _validate_prefixed_dense_attention(query, key, mask, pair_bias)
    batch_prefix = query.shape[:-4]
    if not prepare_values:
        query, key, value = (
            _shape_only_attention_view(query),
            _shape_only_attention_view(key),
            _shape_only_attention_view(value),
        )
        pair_bias = None if pair_bias is None else _shape_only_attention_view(pair_bias)
    grouped_query = flatten_cuda_operand(query, 0, -5)
    grouped_key = grouped_query if key is query else flatten_cuda_operand(key, 0, -5)
    if value is query:
        grouped_value = grouped_query
    elif value is key:
        grouped_value = grouped_key
    else:
        grouped_value = flatten_cuda_operand(value, 0, -5)
    if mask is not None:
        # Keep the prefix strides so the kernel can address broadcast axes without copying the mask.
        mask = expand_to_shape(
            mask,
            (*batch_prefix, *mask.shape[len(batch_prefix) :]),
            "pair_bias_attention mask prefix must match Q/K or broadcast",
        )
        if not mask_has_heads:
            mask = mask.unsqueeze(-2).unsqueeze(-2) if mask_kind == MASK_KEY else mask.unsqueeze(-3)
    grouped_bias = None if pair_bias is None else flatten_cuda_operand(pair_bias, 0, -5)
    return grouped_query, grouped_key, grouped_value, mask, grouped_bias


class PrefixedAttentionOperand(NamedTuple):
    values: Tensor
    offsets: Tensor
    packed_shape: tuple[int, ...]
    restore_axes: tuple[int, ...]
    packed_layout: int
    flattened_static_tokens: bool


def _flatten_attention_groups(
    tensor: NestedTensor, group_order: tuple[int, ...], ragged_groups: bool, *, prepare_values: bool = True
) -> PrefixedAttentionOperand:
    group_rank = tensor.ndim - 4
    ragged = tensor.ragged_dims
    group_axis, token_axis = group_rank - 1, group_rank + 1
    if ragged_groups:
        if ragged not in ((group_axis,), (group_axis, token_axis), (token_axis, group_axis)):
            raise ValueError("pair_bias_attention prefixed Q/K/V require ragged groups and optional ragged tokens")
    elif ragged != () and ragged != (token_axis,):
        raise ValueError("pair_bias_attention prefixed features require static group, head, and channel axes")
    order = tensor.packed_dim_order
    static = order[len(ragged) :]
    tail = tuple(axis for axis in range(group_rank, len(order)) if all(axis != dim for dim in ragged))
    axes = (0, *(static.index(axis) + 1 for axis in (*group_order, *tail)))
    values = tensor.values()
    if not prepare_values:
        values = _shape_only_attention_view(values)
    values = values.permute(axes)
    shape = tuple(values.shape)
    flat = flatten_cuda_operand(values, 1, len(group_order))
    offsets = tensor.packed_offsets(dtype=torch.int64)
    if ragged_groups:
        offsets = offsets * flat.shape[1]
    flattened_static_tokens = ragged == () or ragged == (group_axis,)
    if flattened_static_tokens:
        offsets = offsets * flat.shape[-2]
        flat = flatten_cuda_operand(flat.movedim(-2, 1), 0, 1)
    layout = int(ragged_groups and len(ragged) > 0 and ragged[0] == token_axis)
    restore = tuple(axes.index(axis) for axis in range(len(axes)))
    return PrefixedAttentionOperand(flat, offsets, shape, restore, layout, flattened_static_tokens)


def _prefixed_mask_layout(
    query: NestedTensor,
    key: NestedTensor,
    mask: NestedTensor | None,
    group_order: tuple[int, ...],
    groups: int,
    ragged_groups: bool,
) -> tuple[Tensor, Tensor, int] | None:
    if mask is None or mask.ndim <= 3:
        return None
    tail_rank = mask.ndim - query.ndim + 3
    if not 1 <= tail_rank <= 3:
        raise ValueError("pair_bias_attention prefixed mask must have key, pair, or per-head pair axes")
    values = mask.values()
    table = _attention_operand_layout(query, key, mask, values, group_order, groups, False, ragged_groups)
    return values, table, MASK_KEY if tail_rank == 1 else MASK_PAIR


def _prefixed_bias_layout(
    query: NestedTensor,
    key: NestedTensor,
    bias: NestedTensor | None,
    group_order: tuple[int, ...],
    groups: int,
    ragged_groups: bool,
    *,
    prepare_values: bool = True,
) -> tuple[Tensor, Tensor] | None:
    if bias is None or bias.ndim == 4:
        return None
    if not 4 <= bias.ndim <= query.ndim:
        raise ValueError("pair_bias_attention prefixed bias must have group, head, query, and key axes")
    values = bias.values()
    if not prepare_values:
        values = _shape_only_attention_view(values)
    elif values.is_cuda and is_tracing(values):
        if not is_contiguous(values, false_if_dde=True):
            values = copy_cuda_operand(values, values.dtype)
    else:
        values = values.contiguous()
    table = _attention_operand_layout(query, key, bias, values, group_order, groups, True, ragged_groups)
    return values.reshape(-1, 1, 1), table


def _restore_attention_groups(
    reference: NestedTensor, output: Tensor, layout: PrefixedAttentionOperand
) -> NestedTensor:
    shape = layout.packed_shape
    if layout.flattened_static_tokens:
        output = output.reshape(shape[0], shape[-2], *shape[1:-2], shape[-1]).movedim(1, -2)
    else:
        output = output.reshape(shape)
    return reference.packed_like(output.permute(layout.restore_axes))


@torch.library.custom_op(
    "oops::_prefixed_pair_bias_operand_layout",
    mutates_args=(),
    device_types="cpu",
    schema=(
        "(Tensor query_sizes, Tensor key_sizes, Tensor sizes, Tensor offsets, SymInt[] shape, SymInt[] strides, "
        "int[] order, int[] group_order, int ragged_rank, SymInt groups, bool bias, bool ragged_groups) -> Tensor"
    ),
)
def _prefixed_operand_layout(
    query_sizes: Tensor,
    key_sizes: Tensor,
    sizes: Tensor,
    offsets: Tensor,
    shape: list[int],
    strides: list[int],
    order: list[int],
    group_order: list[int],
    ragged_rank: int,
    groups: int,
    bias: bool,
    ragged_groups: bool,
) -> Tensor:
    batch = query_sizes.shape[0]
    group_rank = len(group_order)
    if key_sizes.shape[0] != batch or sizes.shape[0] != batch:
        raise ValueError("pair_bias_attention nested mask or bias must contain one element per query/key sample")
    rank = sizes.shape[1]
    if bias:
        axes = list(range(group_rank + 3 - rank, group_rank + 3))
        if rank == group_rank + 2:
            prefix = sizes[:, :-3]
            if torch.all((prefix == 1) | (prefix == query_sizes[:, :-4])):
                axes = [*range(group_rank - 1), group_rank, group_rank + 1, group_rank + 2]
    elif (
        ragged_groups
        and rank == group_rank + 2
        and group_rank - 1 in order[:ragged_rank]
        and group_rank not in order[:ragged_rank]
        and torch.equal(sizes[:, -2], query_sizes[:, -3])
    ):
        # With ragged groups, a static (H, K) tail selects heads even when H equals Q.
        axes = [*range(group_rank + 1), group_rank + 2]
    else:
        axes = [*range(group_rank), *range(group_rank + 3 - (rank - group_rank), group_rank + 3)]
    expected = torch.cat((query_sizes[:, :-1], key_sizes[:, -2:-1]), 1)
    logical = expected.new_ones(expected.shape)
    logical[:, axes] = sizes
    if not torch.all((logical == expected) | (logical == 1)):
        raise ValueError("pair_bias_attention prefixed mask or bias axes must match or be singleton")
    if not bias and not torch.equal(logical[:, -1], expected[:, -1]):
        raise ValueError("pair_bias_attention prefixed mask key axis must match the keys")

    ragged_sizes = sizes[:, order[:ragged_rank]]
    if (
        offsets.shape != (batch + 1,)
        or offsets[0] != 0
        or offsets[-1] != shape[0]
        or not torch.equal(offsets.diff(), ragged_sizes.prod(dim=1))
    ):
        raise ValueError("pair_bias_attention prefixed attention offsets must match its element sizes")
    if not torch.all(sizes[:, order[ragged_rank:]] == offsets.new_tensor(shape[1:])):
        raise ValueError("pair_bias_attention prefixed attention static axes must match its packed values")
    ragged_strides = offsets.new_empty((batch, 0))
    if ragged_rank:
        ragged_strides = torch.cat(
            (
                torch.cumprod(ragged_sizes.flip((1,)), dim=1).flip((1,))[:, 1:] * strides[0],
                offsets.new_full((batch, 1), strides[0]),
            ),
            1,
        )
    physical = torch.cat((ragged_strides, offsets.new_tensor(strides[1:])[None].expand(batch, -1)), 1)
    logical_strides = torch.zeros_like(logical)
    logical_strides[:, [axes[axis] for axis in order]] = physical
    logical_strides = torch.where(logical == 1, 0, logical_strides)
    base = offsets[:-1, None] * strides[0]
    if bias:
        owned = logical[:, group_order].prod(1, keepdim=True)
        descriptor = torch.cat((base, owned, logical[:, -3:], owned.new_zeros((batch, 1)), logical_strides[:, -3:]), 1)
    else:
        descriptor = torch.cat((base, base.new_zeros((batch, 1)), logical_strides[:, -3:]), 1)
    if ragged_groups:
        # A sample's group factors stay compact even when its ragged group count is large.
        factors: tuple[Tensor, ...] = (logical_strides[:, group_order], expected[:, group_order])
        if bias:
            factors = (*factors, logical[:, group_order])
        descriptor = torch.cat((descriptor, *factors), 1)
        return torch.cat((descriptor, descriptor.new_zeros((1, descriptor.shape[1]))), 0)
    compact = offsets.new_zeros((batch, groups))
    group_indices = torch.arange(groups, dtype=torch.int64, device=offsets.device)[None, :]
    remaining = group_indices
    for axis in reversed(group_order):
        extent = expected[:, axis, None].clamp_min(1)
        compact += (remaining % extent) * logical_strides[:, axis, None]
        remaining = remaining // extent
    descriptor = torch.cat((descriptor, compact), 1)
    if bias:
        owned = logical[:, group_order].prod(1, keepdim=True)
        # Enumerate each bias group's attention owners in deterministic group order.
        share = groups // owned.clamp_min(1)
        owner = group_indices // share.clamp_min(1)
        replica = group_indices % share.clamp_min(1)
        inverse = offsets.new_zeros((batch, groups))
        stride = offsets.new_ones((batch, 1))
        for axis in reversed(group_order):
            extent = expected[:, axis, None].clamp_min(1)
            owned_extent = logical[:, axis, None].clamp_min(1)
            varies = owned_extent != 1
            inverse += torch.where(varies, owner % owned_extent, replica % extent) * stride
            owner = owner // owned_extent
            replica = replica // torch.where(varies, 1, extent)
            stride = stride * extent
        descriptor = torch.cat((descriptor, inverse), 1)
    return torch.cat((descriptor, descriptor.new_zeros((1, descriptor.shape[1]))), 0)


@_prefixed_operand_layout.register_fake
def _prefixed_operand_layout_fake(
    query_sizes, key_sizes, sizes, offsets, shape, strides, order, group_order, ragged_rank, groups, bias, ragged_groups
):
    width = _descriptor_width(groups, len(group_order), bias, ragged_groups)
    return offsets.new_empty((query_sizes.shape[0] + 1, width))


def _descriptor_width(groups: int, group_rank: int, bias: bool, ragged_groups: bool) -> int:
    if ragged_groups:
        return 9 + 3 * group_rank if bias else 5 + 2 * group_rank
    return 9 + 2 * groups if bias else 5 + groups


def _attention_operand_layout(
    query: NestedTensor,
    key: NestedTensor,
    operand: NestedTensor,
    values: Tensor,
    group_order: tuple[int, ...],
    groups: int,
    bias: bool,
    ragged_groups: bool,
) -> Tensor:
    inputs = (
        query.element_sizes(dtype=torch.int64),
        key.element_sizes(dtype=torch.int64),
        operand.element_sizes(dtype=torch.int64),
        operand.packed_offsets(dtype=torch.int64),
    )
    shape = tuple(values.shape)
    strides = values.stride() if bias else make_contiguous_strides_for(shape)
    extra = (
        shape,
        strides,
        operand.packed_dim_order,
        group_order,
        len(operand.ragged_dims),
        groups,
        bias,
        ragged_groups,
    )
    if (
        not is_compiling()
        and not is_in_torch_dispatch_mode()
        and not functorch_transforms_active()
        and all(type(extent) is int for extent in (*shape, *strides, groups))
    ):
        width = _descriptor_width(groups, len(group_order), bias, ragged_groups)
        metadata_key = _metadata_cache_key(inputs, output_elements=(inputs[0].shape[0] + 1) * width)
        if metadata_key is not None:
            return _cached_pair_bias_metadata(_prefixed_operand_layout, metadata_key, extra)
    return _prefixed_operand_layout(*inputs, *extra)
