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
from typing import Any

import torch
from danling.tensors import NestedTensor
from torch import Tensor
from torch.utils._python_dispatch import is_in_torch_dispatch_mode

from oops.attention.flash import MASK_KEY, MASK_NONE, MASK_PAIR
from oops.runtime import (
    cuda_device_context,
    flatten_cuda_operand,
    functorch_transforms_active,
    is_compiling,
    require_strided,
)
from oops.runtime.capture import copy_captured_metadata
from oops.runtime.nested import rectangular_packed_values, rectangular_values


def _shape_only_attention_view(value: Tensor) -> Tensor:
    require_strided("pair_bias_attention", value)
    return value.detach().as_strided(value.shape, (0,) * value.ndim)


def _rectangular_attention_values(tensor: NestedTensor, *, prepare_values: bool) -> tuple[Tensor, bool, Tensor]:
    logical = rectangular_values(tensor)
    if not prepare_values:
        logical = _shape_only_attention_view(logical)
    implicit_group = logical.ndim == 4
    if implicit_group:
        logical = logical.unsqueeze(1)
    tokens = logical.shape[-2]
    values = flatten_cuda_operand(logical.permute(0, 3, 1, 2, 4), 0, 1)
    return values, implicit_group, tensor.packed_offsets(dtype=torch.int64) * tokens


def _wrap_rectangular_attention_values(reference: NestedTensor, values: Tensor) -> NestedTensor:
    shape = rectangular_values(reference).shape
    if len(shape) == 4:
        batch, heads, tokens, channels = shape
        logical = values.reshape(batch, tokens, heads, channels).transpose(1, 2)
    else:
        batch, groups, heads, tokens, channels = shape
        logical = values.reshape(batch, tokens, groups, heads, channels).permute(0, 2, 3, 1, 4)
    return reference.packed_like(rectangular_packed_values(reference, logical))


def _nested_attention_metadata(
    query_offsets: Tensor,
    query_total_tokens: int,
    key_offsets: Tensor,
    key_total_tokens: int,
    value_offsets: Tensor,
    value_total_tokens: int,
    num_groups: int,
    mask_rows: Tensor | None,
    mask_inner: Tensor | None,
    mask_packed: Tensor | None,
    mask_kind: int,
    mask_total_cells: int,
    mask_groups: int,
) -> Tensor:
    inputs = (
        query_offsets,
        query_total_tokens,
        key_offsets,
        key_total_tokens,
        value_offsets,
        value_total_tokens,
        num_groups,
        mask_rows,
        mask_inner,
        mask_packed,
        mask_kind,
        mask_total_cells,
        mask_groups,
    )
    if is_compiling() or is_in_torch_dispatch_mode() or functorch_transforms_active():
        return _canonicalize_nested_pair_bias_attention_metadata(*inputs)
    if all(value is None or type(value) is int or type(value) is Tensor for value in inputs):
        key = _metadata_cache_key(inputs)
        if key is not None:
            return _cached_pair_bias_metadata(_validate_nested_pair_bias_attention_metadata, key)
        return _validate_nested_pair_bias_attention_metadata(*inputs)
    return _canonicalize_nested_pair_bias_attention_metadata(*inputs)


def _grouped_attention_metadata(
    query_sizes: Tensor,
    query_offsets: Tensor,
    query_total_tokens: int,
    key_sizes: Tensor,
    key_offsets: Tensor,
    key_total_tokens: int,
    value_sizes: Tensor,
    value_offsets: Tensor,
    value_total_tokens: int,
    num_heads: int,
    mask_rows: Tensor | None,
    mask_inner: Tensor | None,
    mask_packed: Tensor | None,
    mask_kind: int,
    mask_total_cells: int,
    mask_groups: int,
    packed_layout: int,
    prefix_groups: int | None,
) -> Tensor:
    inputs = (
        query_sizes,
        query_offsets,
        query_total_tokens,
        key_sizes,
        key_offsets,
        key_total_tokens,
        value_sizes,
        value_offsets,
        value_total_tokens,
        num_heads,
        mask_rows,
        mask_inner,
        mask_packed,
        mask_kind,
        mask_total_cells,
        mask_groups,
        packed_layout,
        prefix_groups,
    )
    if is_compiling() or is_in_torch_dispatch_mode() or functorch_transforms_active():
        return _canonicalize_grouped_pair_bias_attention_metadata(*inputs)
    key = _metadata_cache_key(inputs)
    if key is not None:
        return _cached_pair_bias_metadata(_canonicalize_grouped_pair_bias_attention_metadata, key)
    return _canonicalize_grouped_pair_bias_attention_metadata(*inputs)


def _pair_bias_attention_sample_table(table: Tensor, device: torch.device) -> Tensor:
    if is_compiling() and table.device.type == "cpu" and device.type == "cuda":
        return _pair_bias_sample_table_device(table, device)
    if (
        is_compiling()
        or type(table) is not Tensor
        or is_in_torch_dispatch_mode()
        or functorch_transforms_active()
        or device.type != "cuda"
    ):
        return table.to(device=device)
    return _materialize_pair_bias_sample_table(table, device)


def _pair_bias_attention_sample_tables(
    query: tuple[Tensor, NestedTensor | None],
    key: tuple[Tensor, NestedTensor | None],
    mask: tuple[Tensor, NestedTensor | None] | None,
    bias: tuple[Tensor, NestedTensor | None] | None,
    device: torch.device,
    *,
    prepare_values: bool,
) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None]:
    if not prepare_values:
        return query[0], key[0], None if mask is None else mask[0], None if bias is None else bias[0]
    compiling = is_compiling()
    tables = [entry[0] for entry in (query, key, mask, bias) if entry is not None]
    materialize: Callable[[Tensor, torch.device], Tensor] | None = None
    if compiling and device.type == "cuda" and all(table.device.type == "cpu" for table in tables):
        materialize = _pair_bias_sample_table_device
    elif (
        not compiling
        and device.type == "cuda"
        and not is_in_torch_dispatch_mode()
        and not functorch_transforms_active()
        and all(type(table) is Tensor for table in tables)
    ):
        with cuda_device_context(device):
            if torch.cuda.is_current_stream_capturing():
                materialize = copy_captured_metadata
    if materialize is not None:
        flat = materialize(torch.cat([table.reshape(-1) for table in tables]), device)
        chunks = flat.split([table.numel() for table in tables])
        packed = iter(chunk.reshape(table.shape) for chunk, table in zip(chunks, tables, strict=True))
        return (
            next(packed),
            next(packed),
            next(packed) if mask else None,
            next(packed) if bias else None,
        )

    def transfer(entry: tuple[Tensor, NestedTensor | None]) -> Tensor:
        table, reference = entry
        if reference is not None and not compiling:
            return reference.packed_offsets(device=device, dtype=torch.int64)
        return _pair_bias_attention_sample_table(table, device)

    return transfer(query), transfer(key), transfer(mask) if mask else None, transfer(bias) if bias else None


def _validate_token_offsets(
    operand: str,
    offsets: Tensor,
    total_tokens: int,
) -> Tensor:
    if offsets.device.type != "cpu" or offsets.dtype is not torch.int64 or offsets.dim() != 1:
        raise ValueError(f"pair_bias_attention {operand} packed offsets must be a one-dimensional CPU int64 tensor")
    if offsets.numel() == 0:
        raise ValueError(f"pair_bias_attention {operand} packed offsets must include the initial zero")
    if int(offsets[0]) != 0 or bool(torch.any(offsets[1:] < offsets[:-1])):
        raise ValueError(f"pair_bias_attention {operand} packed offsets must be monotonic and start at zero")
    sizes = offsets[1:] - offsets[:-1]
    if int(offsets[-1]) != total_tokens:
        raise ValueError(
            f"pair_bias_attention {operand} packed layout covers {int(offsets[-1])} tokens, "
            f"but packed values contain {total_tokens}"
        )
    return sizes


def _validate_pair_offsets(
    operand: str,
    row_offsets: Tensor,
    inner_offsets: Tensor,
    packed_offsets: Tensor,
    query_sizes: Tensor,
    key_sizes: Tensor,
) -> int:
    for level, offsets in (
        ("row", row_offsets),
        ("inner", inner_offsets),
        ("packed", packed_offsets),
    ):
        if offsets.device.type != "cpu" or offsets.dtype is not torch.int64 or offsets.dim() != 1:
            raise ValueError(
                f"pair_bias_attention {operand} {level} offsets must be a one-dimensional CPU int64 tensor"
            )
        if int(offsets[0]) != 0 or bool(torch.any(offsets[1:] < offsets[:-1])):
            raise ValueError(f"pair_bias_attention {operand} {level} offsets must be monotonic and start at zero")
    if row_offsets.shape[0] != query_sizes.shape[0] + 1 or packed_offsets.shape != row_offsets.shape:
        raise ValueError(f"pair_bias_attention {operand} must have one packed boundary per sample")
    expected_query_offsets = torch.cat((query_sizes.new_zeros((1,)), query_sizes.cumsum(0)))
    if not torch.equal(row_offsets, expected_query_offsets):
        raise ValueError(f"pair_bias_attention {operand} query axis must match Q_i for every sample")
    if inner_offsets.numel() != int(row_offsets[-1]) + 1:
        raise ValueError(f"pair_bias_attention {operand} inner offsets do not cover every query row")
    sample_indices = torch.repeat_interleave(
        torch.arange(query_sizes.numel(), device=query_sizes.device, dtype=torch.int64),
        query_sizes,
    )
    expected_key_widths = key_sizes.index_select(0, sample_indices)
    if not torch.equal(inner_offsets[1:] - inner_offsets[:-1], expected_key_widths):
        raise ValueError(f"pair_bias_attention {operand} key axis must match K_i for every query row")
    expected_packed = inner_offsets.index_select(0, row_offsets)
    if not torch.equal(packed_offsets, expected_packed):
        raise ValueError(f"pair_bias_attention {operand} query/key axes must match Q_i and K_i for every sample")
    return int(packed_offsets[-1])


_NESTED_PAIR_BIAS_METADATA_SCHEMA = (
    "(Tensor query_offsets, SymInt query_total_tokens, Tensor key_offsets, SymInt key_total_tokens, "
    "Tensor value_offsets, SymInt value_total_tokens, SymInt num_groups, "
    "Tensor? mask_rows, Tensor? mask_inner, Tensor? mask_packed, int mask_kind, "
    "SymInt mask_total_cells, SymInt mask_groups) -> Tensor"
)


@torch.library.custom_op(
    "oops::_canonicalize_nested_pair_bias_attention_metadata",
    mutates_args=(),
    device_types="cpu",
    schema=_NESTED_PAIR_BIAS_METADATA_SCHEMA,
)
def _canonicalize_nested_pair_bias_attention_metadata(
    query_offsets: Tensor,
    query_total_tokens: int,
    key_offsets: Tensor,
    key_total_tokens: int,
    value_offsets: Tensor,
    value_total_tokens: int,
    num_groups: int,
    mask_rows: Tensor | None,
    mask_inner: Tensor | None,
    mask_packed: Tensor | None,
    mask_kind: int,
    mask_total_cells: int,
    mask_groups: int,
) -> Tensor:
    return _validate_nested_pair_bias_attention_metadata(
        query_offsets,
        query_total_tokens,
        key_offsets,
        key_total_tokens,
        value_offsets,
        value_total_tokens,
        num_groups,
        mask_rows,
        mask_inner,
        mask_packed,
        mask_kind,
        mask_total_cells,
        mask_groups,
    )


def _validate_nested_pair_bias_attention_metadata(
    query_offsets: Tensor,
    query_total_tokens: int,
    key_offsets: Tensor,
    key_total_tokens: int,
    value_offsets: Tensor,
    value_total_tokens: int,
    num_groups: int,
    mask_rows: Tensor | None,
    mask_inner: Tensor | None,
    mask_packed: Tensor | None,
    mask_kind: int,
    mask_total_cells: int,
    mask_groups: int,
) -> Tensor:
    query_sizes = _validate_token_offsets("query", query_offsets, query_total_tokens)
    key_sizes = _validate_token_offsets("key", key_offsets, key_total_tokens)
    _validate_token_offsets("value", value_offsets, value_total_tokens)
    if key_offsets.shape != query_offsets.shape:
        raise ValueError("pair_bias_attention query and key must contain the same number of samples")
    if not torch.equal(value_offsets, key_offsets) or value_total_tokens != key_total_tokens:
        raise ValueError("pair_bias_attention value layout must match the key layout per sample")

    if mask_rows is None:
        if (
            mask_inner is not None
            or mask_packed is not None
            or mask_kind != MASK_NONE
            or mask_total_cells != 0
            or mask_groups != 0
        ):
            raise ValueError("pair_bias_attention mask metadata is incomplete")
    else:
        if mask_packed is None:
            raise ValueError("pair_bias_attention mask metadata is incomplete")
        if mask_groups not in (1, num_groups):
            raise ValueError("pair_bias_attention mask sample axis must be uniformly 1 or S")
        if mask_kind == MASK_KEY:
            if (
                mask_inner is not None
                or not torch.equal(mask_rows, key_offsets)
                or not torch.equal(mask_packed, key_offsets)
            ):
                raise ValueError("pair_bias_attention key mask lengths must match K_i per sample")
            mask_positions = key_total_tokens
        elif mask_kind == MASK_PAIR:
            if mask_inner is None:
                raise ValueError("pair_bias_attention pair mask metadata is incomplete")
            mask_positions = _validate_pair_offsets(
                "pair mask",
                mask_rows,
                mask_inner,
                mask_packed,
                query_sizes,
                key_sizes,
            )
        else:
            raise ValueError("pair_bias_attention mask must use key or pair form")
        if mask_total_cells != mask_positions * mask_groups:
            raise ValueError("pair_bias_attention mask packed values do not match its declared layout")

    return query_offsets.new_ones((), dtype=torch.bool)


@torch.library.register_fake(_canonicalize_nested_pair_bias_attention_metadata)
def _canonicalize_nested_pair_bias_attention_metadata_fake(
    query_offsets: Tensor,
    query_total_tokens: int,
    key_offsets: Tensor,
    key_total_tokens: int,
    value_offsets: Tensor,
    value_total_tokens: int,
    num_groups: int,
    mask_rows: Tensor | None,
    mask_inner: Tensor | None,
    mask_packed: Tensor | None,
    mask_kind: int,
    mask_total_cells: int,
    mask_groups: int,
) -> Tensor:
    del (
        query_total_tokens,
        key_offsets,
        key_total_tokens,
        value_offsets,
        value_total_tokens,
        num_groups,
        mask_rows,
        mask_inner,
        mask_packed,
        mask_kind,
        mask_total_cells,
        mask_groups,
    )
    return torch.empty((), device=query_offsets.device, dtype=torch.bool)


def _metadata_cache_key(inputs: tuple[Any, ...], *, output_elements: int = 0) -> tuple[Any, ...] | None:
    tensors = tuple(value for value in inputs if isinstance(value, Tensor))
    if (
        all(
            type(tensor) is Tensor
            and tensor.device.type == "cpu"
            and tensor.dtype is torch.int64
            and tensor.ndim in (1, 2)
            for tensor in tensors
        )
        and all(isinstance(value, Tensor) or value is None or type(value) is int for value in inputs)
        and not torch.overrides.has_torch_function(tensors)
        and sum(tensor.numel() for tensor in tensors) + output_elements <= 8192
    ):
        return tuple(
            (value.dtype, tuple(value.shape), tuple(value.flatten().tolist())) if isinstance(value, Tensor) else value
            for value in inputs
        )
    return None


@lru_cache(maxsize=128)
@torch.inference_mode(False)
@torch.no_grad()
def _cached_pair_bias_metadata(
    validator: Callable[..., Tensor], key: tuple[Any, ...], extra: tuple[Any, ...] = ()
) -> Tensor:
    inputs = tuple(
        torch.tensor(value[2], dtype=value[0], device="cpu").reshape(value[1]) if isinstance(value, tuple) else value
        for value in key
    )
    return validator(*inputs, *extra)


@torch.library.custom_op(
    "oops::_canonicalize_grouped_pair_bias_attention_metadata",
    mutates_args=(),
    device_types="cpu",
)
def _canonicalize_grouped_pair_bias_attention_metadata(
    query_sizes: Tensor,
    query_offsets: Tensor,
    query_total_tokens: int,
    key_sizes: Tensor,
    key_offsets: Tensor,
    key_total_tokens: int,
    value_sizes: Tensor,
    value_offsets: Tensor,
    value_total_tokens: int,
    num_heads: int,
    mask_rows: Tensor | None,
    mask_inner: Tensor | None,
    mask_packed: Tensor | None,
    mask_kind: int,
    mask_total_cells: int,
    mask_groups: int,
    packed_layout: int,
    prefix_groups: int | None,
) -> Tensor:
    if packed_layout < 0 or packed_layout >= 64 or any((packed_layout >> shift) & 3 == 3 for shift in (0, 2, 4)):
        raise ValueError("pair_bias_attention grouped tensor layouts must be 0, 1, or 2")
    rank = query_sizes.shape[1] if prefix_groups is not None else 4
    for operand, sizes in (("query", query_sizes), ("key", key_sizes), ("value", value_sizes)):
        if sizes.device.type != "cpu" or sizes.dtype is not torch.int64 or sizes.dim() != 2 or sizes.shape[1] != rank:
            raise ValueError(
                f"pair_bias_attention {operand} requires CPU int64 (groups, heads, tokens, channels) element sizes"
            )
        if sizes.shape != query_sizes.shape:
            raise ValueError("pair_bias_attention grouped Q/K/V must contain the same number of samples")
        if bool(torch.any(sizes < 0)):
            raise ValueError("pair_bias_attention element sizes cannot be negative")
        if not torch.equal(sizes[:, (*range(rank - 2), -1)], query_sizes[:, (*range(rank - 2), -1)]):
            raise ValueError("pair_bias_attention grouped Q/K/V must share group counts, H, and D per sample")
    groups = query_sizes[:, 0] if prefix_groups is None else query_sizes[:, :-3].prod(dim=1)
    query_lengths, key_lengths = query_sizes[:, -2], key_sizes[:, -2]
    if not torch.equal(value_sizes, key_sizes):
        raise ValueError("pair_bias_attention grouped value layout must match the key layout per sample")
    for operand, offsets, total, lengths in (
        ("query", query_offsets, query_total_tokens, query_lengths),
        ("key", key_offsets, key_total_tokens, key_lengths),
        ("value", value_offsets, value_total_tokens, key_lengths),
    ):
        cells = _validate_token_offsets(operand, offsets, total)
        if not torch.equal(cells, groups * lengths):
            raise ValueError(f"pair_bias_attention {operand} packed offsets must cover groups * tokens per sample")
    if not bool(torch.all(query_sizes[:, -3] == num_heads)):
        raise ValueError("pair_bias_attention grouped head sizes must match packed Q/K/V")
    token_key_offsets = torch.cat((key_lengths.new_zeros((1,)), key_lengths.cumsum(0)))

    if mask_rows is None:
        if (
            mask_inner is not None
            or mask_packed is not None
            or mask_kind != MASK_NONE
            or mask_total_cells
            or mask_groups
        ):
            raise ValueError("pair_bias_attention mask metadata is incomplete")
    else:
        if mask_packed is None:
            raise ValueError("pair_bias_attention mask metadata is incomplete")
        if mask_groups != 1 and not bool(torch.all(groups == mask_groups)):
            raise ValueError("pair_bias_attention mask group axis must be shared or match S_i for every sample")
        if mask_kind == MASK_KEY:
            if (
                mask_inner is not None
                or not torch.equal(mask_rows, token_key_offsets)
                or not torch.equal(mask_packed, token_key_offsets)
            ):
                raise ValueError("pair_bias_attention shared key mask lengths must match K_i per sample")
            positions = int(token_key_offsets[-1])
        elif mask_kind == MASK_PAIR and mask_inner is not None:
            positions = _validate_pair_offsets(
                "pair mask", mask_rows, mask_inner, mask_packed, query_lengths, key_lengths
            )
        else:
            raise ValueError("pair_bias_attention mask metadata is incomplete")
        expected_values = positions * mask_groups
        if mask_total_cells != expected_values:
            raise ValueError("pair_bias_attention mask packed values do not match its declared layout")

    columns: tuple[Tensor, ...] = (
        query_offsets,
        torch.cat((groups, groups.new_zeros((1,)))),
        torch.full_like(query_offsets, packed_layout),
    )
    if prefix_groups is not None:
        columns = (*columns, torch.full_like(query_offsets, prefix_groups))
    return torch.stack(columns, dim=1)


@_canonicalize_grouped_pair_bias_attention_metadata.register_fake
def _canonicalize_grouped_pair_bias_attention_metadata_fake(
    query_sizes: Tensor,
    query_offsets: Tensor,
    query_total_tokens: int,
    key_sizes: Tensor,
    key_offsets: Tensor,
    key_total_tokens: int,
    value_sizes: Tensor,
    value_offsets: Tensor,
    value_total_tokens: int,
    num_heads: int,
    mask_rows: Tensor | None,
    mask_inner: Tensor | None,
    mask_packed: Tensor | None,
    mask_kind: int,
    mask_total_cells: int,
    mask_groups: int,
    packed_layout: int,
    prefix_groups: int | None,
) -> Tensor:
    return query_offsets.new_empty((query_offsets.shape[0], 3 if prefix_groups is None else 4))


@torch.library.custom_op(
    "oops::_pair_bias_sample_table_device",
    mutates_args=(),
    schema="(Tensor table, Device device) -> Tensor",
    device_types="cpu",
)
def _pair_bias_sample_table_device(table: Tensor, device: torch.device) -> Tensor:
    return _materialize_pair_bias_sample_table(table, device)


@_pair_bias_sample_table_device.register_fake
def _pair_bias_sample_table_device_fake(table: Tensor, device: torch.device) -> Tensor:
    return table.new_empty(table.shape, device=device)


def _materialize_pair_bias_sample_table(table: Tensor, device: torch.device) -> Tensor:
    with cuda_device_context(device):
        if torch.cuda.is_current_stream_capturing():
            return copy_captured_metadata(table, device)
        key = tuple(table.shape), tuple(table.flatten().tolist())
        result = _cached_grouped_sample_table(key, device)
        result.record_stream(torch.cuda.current_stream(device))
        return result


@lru_cache(maxsize=128)
@torch.inference_mode(False)
@torch.no_grad()
def _cached_grouped_sample_table(key: tuple, device: torch.device) -> Tensor:
    return torch.tensor(key[1], dtype=torch.int64, device=device).reshape(key[0])
