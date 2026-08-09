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

from functools import lru_cache
from typing import Any

import torch
from torch import Tensor
from torch._prims_common import is_contiguous

from oops.runtime import (
    copy_cuda_operand,
    cuda_device_context,
    is_compiling,
    is_tracing,
    plain_tensor_call,
    unsupported,
)
from oops.runtime.capture import copy_captured_metadata, copy_cpu_geometry_to_cuda

from .triton.generic import _launch_reduce_broadcast_axes

_OPERATOR = "triangle_attention"


def _require_bool_mask(mask: Tensor | None) -> None:
    if mask is not None and mask.dtype is not torch.bool:
        raise unsupported(_OPERATOR, "requires a bool keep-mask", mask_dtype=mask.dtype)


def _compiled_cuda(tensor: Tensor) -> bool:
    return tensor.is_cuda and is_tracing(tensor)


def _pack_operand(tensor: Tensor) -> Tensor:
    if _compiled_cuda(tensor):
        return tensor if is_contiguous(tensor, false_if_dde=True) else copy_cuda_operand(tensor, tensor.dtype)
    return tensor.contiguous()


def _sample_table(
    query_rows: Tensor,
    query_packed: Tensor,
    query_total_cells: int,
    key_rows: Tensor,
    key_packed: Tensor,
    key_total_cells: int,
    value_rows: Tensor,
    value_packed: Tensor,
    value_total_cells: int,
    mask_rows: Tensor | None,
    mask_packed: Tensor | None,
    mask_total_cells: int,
    bias_groups: Tensor | None,
    bias_packed: Tensor | None,
    bias_mode: int,
    bias_total_values: int,
    *,
    device: torch.device | None = None,
    num_prefixes: int = 1,
    num_heads: int = 1,
) -> Tensor:
    inputs = (
        query_rows,
        query_packed,
        query_total_cells,
        key_rows,
        key_packed,
        key_total_cells,
        value_rows,
        value_packed,
        value_total_cells,
        mask_rows,
        mask_packed,
        mask_total_cells,
        bias_groups,
        bias_packed,
        bias_mode,
        bias_total_values,
        num_prefixes,
        num_heads,
    )
    tensors = tuple(value for value in inputs if isinstance(value, Tensor))
    plain = plain_tensor_call(*tensors) and all(
        type(tensor) is Tensor
        and tensor.device.type == "cpu"
        and tensor.dim() == 1
        and tensor.dtype in (torch.int32, torch.int64)
        for tensor in tensors
    )
    capturing = False
    if plain and device is not None and device.type == "cuda":
        with cuda_device_context(device):
            capturing = torch.cuda.is_current_stream_capturing()
    if plain and not capturing and query_rows.numel() <= 1025 and sum(tensor.numel() for tensor in tensors) <= 8192:
        key = tuple(
            (value.dtype, tuple(value.shape), tuple(value.tolist())) if isinstance(value, Tensor) else value
            for value in inputs
        )
        result = _cached_sample_table(key, device)
        if result.device.type == "cuda":
            result.record_stream(torch.cuda.current_stream(result.device))
        return result
    if capturing:
        assert device is not None
        return copy_captured_metadata(_build_sample_table(*inputs), device)
    result = _triangle_attention_sample_table(*inputs)
    if device is None:
        return result
    if device.type == "cuda" and is_compiling():
        return copy_cpu_geometry_to_cuda(result, device)
    return result.to(device)


def _square_row_sizes(operator: str, operand: str, row_offsets: Tensor, packed_offsets: Tensor, total: int) -> Tensor:
    if row_offsets.numel() == 0 or packed_offsets.shape != row_offsets.shape:
        raise ValueError(f"{operator} {operand} packed offsets must contain one boundary per sample")
    row_sizes = row_offsets[1:] - row_offsets[:-1]
    if bool(torch.any(row_sizes < 0)):
        raise ValueError(f"{operator} {operand} row offsets must be nondecreasing")
    if not torch.equal(packed_offsets[1:] - packed_offsets[:-1], row_sizes.square()):
        raise ValueError(f"{operator} {operand} token dims must be square (N, N) per sample")
    if int(packed_offsets[-1]) != total:
        raise ValueError(f"{operator} {operand} packed values must match the pair offsets")
    return row_sizes


_TRIANGLE_ATTENTION_SAMPLE_TABLE_SCHEMA = (
    "(Tensor query_rows, Tensor query_packed, SymInt query_total_cells, "
    "Tensor key_rows, Tensor key_packed, SymInt key_total_cells, "
    "Tensor value_rows, Tensor value_packed, SymInt value_total_cells, "
    "Tensor? mask_rows, Tensor? mask_packed, SymInt mask_total_cells, "
    "Tensor? bias_groups, Tensor? bias_packed, int bias_mode, "
    "SymInt bias_total_values, SymInt num_prefixes, SymInt num_heads) -> Tensor"
)


@lru_cache(maxsize=128)
@torch.inference_mode(False)
def _cached_sample_table(key: tuple, device: torch.device | None) -> Tensor:
    # Cached geometry must remain saveable by later autograd calls.
    inputs: tuple[Any, ...] = tuple(
        torch.tensor(value[2], dtype=value[0]).reshape(value[1]) if isinstance(value, tuple) else value for value in key
    )
    result = _build_sample_table(*inputs)
    return result if device is None else result.to(device)


@torch.library.custom_op(
    "oops::_triangle_attention_sample_table",
    mutates_args=(),
    device_types="cpu",
    schema=_TRIANGLE_ATTENTION_SAMPLE_TABLE_SCHEMA,
)
def _triangle_attention_sample_table(
    query_rows: Tensor,
    query_packed: Tensor,
    query_total_cells: int,
    key_rows: Tensor,
    key_packed: Tensor,
    key_total_cells: int,
    value_rows: Tensor,
    value_packed: Tensor,
    value_total_cells: int,
    mask_rows: Tensor | None,
    mask_packed: Tensor | None,
    mask_total_cells: int,
    bias_groups: Tensor | None,
    bias_packed: Tensor | None,
    bias_mode: int,
    bias_total_values: int,
    num_prefixes: int,
    num_heads: int,
) -> Tensor:
    r"""Table columns: cell_start, cols, groups, bias_start, bias_groups,
    bias_group_stride, bias_head_stride, cell_stride. Bias modes: 0 absent, 1 shared, 2 per row.
    """
    return _build_sample_table(
        query_rows,
        query_packed,
        query_total_cells,
        key_rows,
        key_packed,
        key_total_cells,
        value_rows,
        value_packed,
        value_total_cells,
        mask_rows,
        mask_packed,
        mask_total_cells,
        bias_groups,
        bias_packed,
        bias_mode,
        bias_total_values,
        num_prefixes,
        num_heads,
    )


def _build_sample_table(
    query_rows: Tensor,
    query_packed: Tensor,
    query_total_cells: int,
    key_rows: Tensor,
    key_packed: Tensor,
    key_total_cells: int,
    value_rows: Tensor,
    value_packed: Tensor,
    value_total_cells: int,
    mask_rows: Tensor | None,
    mask_packed: Tensor | None,
    mask_total_cells: int,
    bias_groups: Tensor | None,
    bias_packed: Tensor | None,
    bias_mode: int,
    bias_total_values: int,
    num_prefixes: int,
    num_heads: int,
) -> Tensor:
    operator = "triangle_attention"
    sizes = _square_row_sizes(operator, "query", query_rows, query_packed, query_total_cells)
    for operand, rows, packed, total in (
        ("key", key_rows, key_packed, key_total_cells),
        ("value", value_rows, value_packed, value_total_cells),
    ):
        if total != query_total_cells or not torch.equal(rows, query_rows) or not torch.equal(packed, query_packed):
            raise ValueError(f"triangle_attention {operand} layout must match the query layout per sample")

    if mask_rows is None:
        if mask_packed is not None or mask_total_cells != 0:
            raise ValueError("triangle_attention mask metadata is incomplete")
    else:
        if mask_packed is None:
            raise ValueError("triangle_attention mask metadata is incomplete")
        if (
            mask_total_cells != query_total_cells
            or not torch.equal(mask_rows, query_rows)
            or not torch.equal(mask_packed, query_packed)
        ):
            raise ValueError("triangle_attention mask layout must match the query layout per sample")

    bias_start = torch.zeros_like(sizes)
    bias_group_counts = torch.ones_like(sizes)
    if bias_mode == 0:
        if bias_groups is not None or bias_packed is not None or bias_total_values != 0:
            raise ValueError("triangle_attention triangle_bias metadata is incomplete")
    elif bias_mode == 1:
        if bias_groups is not None or bias_packed is None:
            raise ValueError("triangle_attention shared triangle_bias metadata is incomplete")
        if bias_packed.shape != query_packed.shape or not torch.equal(bias_packed, query_packed):
            raise ValueError("triangle_attention shared triangle_bias layout must match query per sample")
        if bias_total_values != query_total_cells:
            raise ValueError("triangle_attention shared triangle_bias packed values do not match its layout")
        bias_start = bias_packed[:-1]
    elif bias_mode == 2:
        if bias_groups is None or bias_packed is None:
            raise ValueError("triangle_attention triangle_bias metadata is incomplete")
        if bias_groups.shape != query_rows.shape or bias_packed.shape != query_packed.shape:
            raise ValueError("triangle_attention triangle_bias must have one packed boundary per sample")
        bias_group_counts = bias_groups[1:] - bias_groups[:-1]
        valid_group_counts = (bias_group_counts == 1) | (bias_group_counts == sizes)
        if not bool(torch.all(valid_group_counts)):
            raise ValueError("triangle_attention triangle_bias group axis must be 1 or N_i per sample")
        expected_values = bias_group_counts * sizes.square()
        if not torch.equal(bias_packed[1:] - bias_packed[:-1], expected_values):
            raise ValueError("triangle_attention triangle_bias query/key axes must both have length N_i per sample")
        if int(bias_packed[-1]) != bias_total_values:
            raise ValueError("triangle_attention triangle_bias packed values do not match its layout")
        bias_start = bias_packed[:-1]
    else:
        raise ValueError(f"triangle_attention received invalid triangle_bias metadata mode {bias_mode}")

    columns = (
        query_packed[:-1] * num_prefixes,
        sizes,
        sizes,
        bias_start,
        bias_group_counts,
        sizes.square(),
        torch.full_like(sizes, bias_total_values),
        torch.full_like(sizes, num_prefixes),
    )
    table = torch.stack(columns, dim=1)
    prefix = torch.arange(num_prefixes, dtype=torch.int64, device=table.device)
    offset = torch.tensor((1, 0, 0, bias_total_values * num_heads, 0, 0, 0, 0), dtype=table.dtype, device=table.device)
    return (table[None] + prefix[:, None, None] * offset).flatten(0, 1).contiguous()


@torch.library.register_fake(_triangle_attention_sample_table)
def _triangle_attention_sample_table_fake(
    query_rows: Tensor,
    query_packed: Tensor,
    query_total_cells: int,
    key_rows: Tensor,
    key_packed: Tensor,
    key_total_cells: int,
    value_rows: Tensor,
    value_packed: Tensor,
    value_total_cells: int,
    mask_rows: Tensor | None,
    mask_packed: Tensor | None,
    mask_total_cells: int,
    bias_groups: Tensor | None,
    bias_packed: Tensor | None,
    bias_mode: int,
    bias_total_values: int,
    num_prefixes: int,
    num_heads: int,
) -> Tensor:
    return torch.empty((num_prefixes * (query_rows.shape[0] - 1), 8), device=query_rows.device, dtype=torch.int64)


_BIAS_ORDER_SCHEMA = "(Tensor bias, Tensor? bias_groups, Tensor bias_packed, Tensor query_rows) -> Tensor"


@torch.library.custom_op("oops::_triangle_attention_pack_query_bias", mutates_args=(), schema=_BIAS_ORDER_SCHEMA)
def _triangle_attention_bias_query_major(
    bias: Tensor, bias_groups: Tensor | None, bias_packed: Tensor, query_rows: Tensor
) -> Tensor:
    heads = bias.shape[1]
    pieces = []
    for size, count, start in _bias_blocks(bias_groups, bias_packed, query_rows):
        cells = count * size * size
        block = bias[start : start + cells].reshape(count, size, size, heads)
        pieces.append(block.permute(3, 0, 2, 1).reshape(heads, cells))
    return torch.cat(pieces, dim=1) if pieces else torch.empty((heads, 0), device=bias.device, dtype=bias.dtype)


def _bias_blocks(bias_groups: Tensor | None, bias_packed: Tensor, query_rows: Tensor) -> list[tuple[int, int, int]]:
    sizes = (query_rows[1:] - query_rows[:-1]).tolist()
    counts = [1] * len(sizes) if bias_groups is None else (bias_groups[1:] - bias_groups[:-1]).tolist()
    return list(zip(sizes, counts, bias_packed[:-1].tolist()))


@torch.library.register_fake(_triangle_attention_bias_query_major)
def _triangle_attention_bias_query_major_fake(
    bias: Tensor, bias_groups: Tensor | None, bias_packed: Tensor, query_rows: Tensor
) -> Tensor:
    return torch.empty((bias.shape[1], bias.shape[0]), device=bias.device, dtype=bias.dtype)


@torch.library.custom_op("oops::_triangle_attention_pack_key_bias", mutates_args=(), schema=_BIAS_ORDER_SCHEMA)
def _triangle_attention_bias_key_major(
    bias: Tensor, bias_groups: Tensor | None, bias_packed: Tensor, query_rows: Tensor
) -> Tensor:
    heads = bias.shape[0]
    pieces = []
    for size, count, start in _bias_blocks(bias_groups, bias_packed, query_rows):
        cells = count * size * size
        block = bias[:, start : start + cells].reshape(heads, count, size, size)
        pieces.append(block.permute(1, 3, 2, 0).reshape(cells, heads))
    return torch.cat(pieces, dim=0) if pieces else torch.empty((0, heads), device=bias.device, dtype=bias.dtype)


@torch.library.register_fake(_triangle_attention_bias_key_major)
def _triangle_attention_bias_key_major_fake(
    bias: Tensor, bias_groups: Tensor | None, bias_packed: Tensor, query_rows: Tensor
) -> Tensor:
    return torch.empty((bias.shape[1], bias.shape[0]), device=bias.device, dtype=bias.dtype)


def _bias_query_major_setup_context(ctx, inputs, output) -> None:
    _bias, bias_groups, bias_packed, query_rows = inputs
    ctx.save_for_backward(bias_groups, bias_packed, query_rows)


def _bias_query_major_backward(ctx, grad_output: Tensor):
    bias_groups, bias_packed, query_rows = ctx.saved_tensors
    return _triangle_attention_bias_key_major(grad_output, bias_groups, bias_packed, query_rows), None, None, None


torch.library.register_autograd(
    _triangle_attention_bias_query_major, _bias_query_major_backward, setup_context=_bias_query_major_setup_context
)


@torch.library.custom_op(
    "oops::_triangle_attention_bias_prefix",
    mutates_args=(),
    schema="(Tensor bias, SymInt[] prefix, int tail_rank, bool shared) -> Tensor",
)
def _triangle_attention_bias_prefix(bias: Tensor, prefix: tuple[int, ...], tail_rank: int, shared: bool) -> Tensor:
    if shared and bias.shape[-2] != 1:
        raise ValueError("triangle_attention row-shared nested triangle_bias must have a unit group axis")
    shape = _aligned_bias_shape(bias.shape, len(prefix), tail_rank, shared)
    expanded = bias.reshape(shape).expand(shape[0], *prefix, *shape[-tail_rank:])
    return _prefix_bias_storage(expanded, tail_rank)


def _aligned_bias_shape(shape: tuple[int, ...], prefix_rank: int, tail_rank: int, shared: bool) -> tuple[int, ...]:
    prefix = shape[1 : -tail_rank - int(shared)]
    return (shape[0], *((1,) * (prefix_rank - len(prefix))), *prefix, *shape[-tail_rank:])


def _prefix_bias_storage(bias: Tensor, tail_rank: int) -> Tensor:
    if tail_rank == 1:
        return bias.movedim(0, -1).clone(memory_format=torch.contiguous_format).movedim(-1, 0)
    return bias.clone(memory_format=torch.contiguous_format)


def _empty_prefix_bias(reference: Tensor, shape: tuple[int, ...], tail_rank: int) -> Tensor:
    if tail_rank == 1:
        return torch.empty((*shape[1:], shape[0]), device=reference.device, dtype=reference.dtype).movedim(-1, 0)
    return torch.empty(shape, device=reference.device, dtype=reference.dtype)


@torch.library.register_fake(_triangle_attention_bias_prefix)
def _triangle_attention_bias_prefix_fake(bias: Tensor, prefix: tuple[int, ...], tail_rank: int, shared: bool) -> Tensor:
    return _empty_prefix_bias(bias, (bias.shape[0], *prefix, *bias.shape[-tail_rank:]), tail_rank)


@torch.library.custom_op(
    "oops::_triangle_attention_bias_prefix_backward",
    mutates_args=(),
    schema="(Tensor grad, SymInt[] shape, int tail_rank, bool shared) -> Tensor",
)
def _triangle_attention_bias_prefix_backward(
    grad: Tensor, shape: tuple[int, ...], tail_rank: int, shared: bool
) -> Tensor:
    source = _aligned_bias_shape(shape, grad.dim() - tail_rank - 1, tail_rank, shared)
    if grad.is_cuda:
        reduced = _launch_reduce_broadcast_axes(grad, source, grad.dtype).reshape(shape)
    else:
        reduced = grad.sum_to_size(source).reshape(shape)
    return _prefix_bias_storage(reduced, tail_rank)


@torch.library.register_fake(_triangle_attention_bias_prefix_backward)
def _triangle_attention_bias_prefix_backward_fake(
    grad: Tensor, shape: tuple[int, ...], tail_rank: int, shared: bool
) -> Tensor:
    return _empty_prefix_bias(grad, shape, tail_rank)


def _bias_prefix_setup_context(ctx, inputs, output) -> None:
    bias, _prefix, tail_rank, shared = inputs
    ctx.shape = tuple(bias.shape)
    ctx.tail_rank = tail_rank
    ctx.shared = shared


def _bias_prefix_backward(ctx, grad: Tensor):
    return _triangle_attention_bias_prefix_backward(grad, ctx.shape, ctx.tail_rank, ctx.shared), None, None, None


torch.library.register_autograd(
    _triangle_attention_bias_prefix, _bias_prefix_backward, setup_context=_bias_prefix_setup_context
)

_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in (
    "_triangle_attention_pack_query_bias",
    "_triangle_attention_pack_key_bias",
    "_triangle_attention_bias_prefix",
    "_triangle_attention_bias_prefix_backward",
):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)
