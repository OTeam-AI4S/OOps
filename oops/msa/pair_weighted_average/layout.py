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
from math import prod

import torch
from danling.tensors import NestedTensor
from torch import Tensor
from torch._prims_common import is_contiguous_or_false
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import broadcast_shapes, copy_cuda_operand, is_compiling, is_tracing, require_shape, unsupported
from oops.runtime.capture import copy_cpu_geometry_to_cuda, needs_capture_safe_copy
from oops.runtime.nested import packed_tail_values, rectangular_values


def _broadcast_prefix(first: tuple[int, ...], second: tuple[int, ...]) -> tuple[int, ...]:
    if _concrete((first, second)):
        return _broadcast(first, second)
    return broadcast_shapes(first, second, symbolic=True)


def _resolve_average_layout(shape: tuple[int, ...], pair_prefix: tuple[int, ...]):
    if _concrete((shape, pair_prefix)):
        return _cached_average_layout(shape, pair_prefix)
    return _average_layout(shape, pair_prefix)


def _concrete(shapes: tuple[tuple[int, ...], ...]) -> bool:
    return not is_compiling() and all(type(size) is int for shape in shapes for size in shape)


@lru_cache(maxsize=128)
def _broadcast(first: tuple[int, ...], second: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(torch.broadcast_shapes(first, second))


def _average_layout(shape: tuple[int, ...], pair_prefix: tuple[int, ...]):
    prefix = shape[:-4]
    pair_prefix = (1,) * (len(prefix) - len(pair_prefix)) + pair_prefix
    shared = tuple(index for index, size in enumerate(pair_prefix) if size == 1 and prefix[index] != 1)
    grouped = tuple(index for index in range(len(prefix)) if index not in shared)
    rank = len(prefix)
    seqs, tokens, heads, head_size = shape[-4:]
    permutation = (*grouped, rank + 2, rank + 1, *shared, rank, rank + 3)
    restored = (
        *[prefix[index] for index in grouped],
        heads,
        tokens,
        *[prefix[index] for index in shared],
        seqs,
        head_size,
    )
    keyed = (
        prod(prefix[index] for index in grouped) * heads,
        tokens,
        prod(prefix[index] for index in shared) * seqs * head_size,
    )
    inverse = tuple(permutation.index(index) for index in range(len(shape)))
    return permutation, keyed, (restored, inverse)


_cached_average_layout = lru_cache(maxsize=128)(_average_layout)


def _compact_pair_mask(value: Tensor) -> Tensor:
    if not is_tracing(value) and value.is_contiguous():
        return value
    selectors = tuple(
        (
            slice(0, 1)
            if statically_known_true(value.stride(axis) == 0) and statically_known_true(value.shape[axis] > 0)
            else slice(None)
        )
        for axis in range(value.ndim - 2)
    )
    return value[selectors] if any(selector.stop == 1 for selector in selectors) else value


def _fixed_square_values(reference: NestedTensor, tokens: int, token_axes: tuple[int, int]) -> Tensor:
    ragged = reference.ragged_dims
    if any(all(axis != token_axis for token_axis in token_axes) for axis in ragged):
        raise ValueError("pair_weighted_average fixed-N square operands require a static prefix and channels")
    packed = reference.values()
    if ragged == ():
        return rectangular_values(reference)
    count = reference.element_sizes().shape[0]
    order = reference.packed_dim_order
    values = packed.reshape(count, *((tokens,) * len(ragged)), *packed.shape[1:])
    return values.permute(0, *(order.index(axis) + 1 for axis in range(len(order))))


def _packed_msa_values(msa: NestedTensor, prefix_axes: tuple[int, ...]) -> tuple[Tensor, tuple[int, ...], str]:
    depth_axis = len(prefix_axes)
    token_axis = depth_axis + 1
    channel_axis = depth_axis + 2
    if msa.ragged_dims == (token_axis,):
        order = "token"
        tail = (*prefix_axes, depth_axis, channel_axis)
    elif msa.ragged_dims == (depth_axis,):
        order = "depth"
        tail = (*prefix_axes, token_axis, channel_axis)
    elif msa.ragged_dims == (token_axis, depth_axis):
        order = "transposed"
        tail = (*prefix_axes, channel_axis)
    elif msa.ragged_dims == (depth_axis, token_axis):
        order = "cell"
        tail = (*prefix_axes, channel_axis)
    else:
        raise unsupported(
            "pair_weighted_average",
            "nested MSA requires static prefix and channel axes",
            ragged_dims=msa.ragged_dims,
            packed_dim_order=msa.packed_dim_order,
        )
    values, restore_axes = packed_tail_values(msa, tail)
    return values, restore_axes, order


def _packed_pair_values(pair: NestedTensor, prefix_axes: tuple[int, ...], tokens: int | None) -> tuple[Tensor, bool]:
    token_axes = (len(prefix_axes), len(prefix_axes) + 1)
    if tokens is not None:
        values = _fixed_square_values(pair, tokens, token_axes)
        require_shape(values.shape[-3] == tokens, "nested pair query axis must match fixed N")
        require_shape(values.shape[-2] == tokens, "nested pair key axis must match fixed N")
        return values, False
    transposed = pair.ragged_dims == token_axes[::-1]
    if not (transposed or pair.ragged_dims == token_axes):
        raise unsupported(
            "pair_weighted_average",
            "nested variable-N pair requires both ragged token axes and static prefix and channels",
            ragged_dims=pair.ragged_dims,
            packed_dim_order=pair.packed_dim_order,
        )
    values, _ = packed_tail_values(pair, (*prefix_axes, len(prefix_axes) + 2))
    return values, transposed


def _packed_mask_values(
    pair_mask: NestedTensor, prefix_axes: tuple[int, ...], tokens: int | None
) -> tuple[Tensor, bool]:
    if pair_mask.dim() != len(prefix_axes) + 3:
        raise ValueError("nested pair_mask must share the pair token axes and static prefix")
    token_axes = (len(prefix_axes), len(prefix_axes) + 1)
    if tokens is not None:
        values = _fixed_square_values(pair_mask, tokens, token_axes).detach()
        require_shape(values.shape[-2] == tokens, "nested pair_mask query axis must match fixed N")
        require_shape(values.shape[-1] == tokens, "nested pair_mask key axis must match fixed N")
        return values, False
    transposed = pair_mask.ragged_dims == token_axes[::-1]
    if not (transposed or pair_mask.ragged_dims == token_axes):
        raise ValueError("nested pair_mask must share the pair token axes and static prefix")
    values, _ = packed_tail_values(pair_mask, prefix_axes)
    return values.detach(), transposed


def _packed_offsets(
    msa: NestedTensor, pair: NestedTensor, msa_values: Tensor, tokens: int | None
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    device = msa_values.device
    metadata_device = None if needs_capture_safe_copy(msa_values) else device
    if tokens is not None:
        msa_outer = msa.packed_offsets(device=metadata_device, dtype=torch.int64)
        if metadata_device is None:
            msa_outer = copy_cpu_geometry_to_cuda(msa_outer, device)
        pair_rows = torch.arange(msa_outer.shape[0], device=device, dtype=torch.int64) * tokens
        return msa_outer, msa_outer * tokens, pair_rows, pair_rows * tokens
    device_metadata = (
        msa.ragged_level_offsets(0, device=metadata_device, dtype=torch.int64),
        msa.packed_offsets(device=metadata_device, dtype=torch.int64),
        pair.ragged_level_offsets(0, device=metadata_device, dtype=torch.int64),
        pair.packed_offsets(device=metadata_device, dtype=torch.int64),
    )
    if metadata_device is None:
        offsets = copy_cpu_geometry_to_cuda(torch.stack(device_metadata), device)
        msa_rows, msa_cells, pair_rows, pair_cells = offsets.unbind()
        device_metadata = msa_rows, msa_cells, pair_rows, pair_cells
    return device_metadata


def _can_view_packed_rows(value: Tensor) -> bool:
    # The gather already handles arbitrary channel strides. Flattening the
    # leading dimensions must keep a single constant row stride.
    row_stride = None
    for size, stride in reversed(tuple(zip(value.shape[:-1], value.stride()[:-1], strict=True))):
        if not statically_known_true(size == 1):
            if row_stride is not None and not statically_known_true(stride == row_stride):
                return False
            row_stride = size * stride
    return True


def _pack_nested_values(value: Tensor, tracing: bool) -> Tensor:
    if tracing:
        return value if is_contiguous_or_false(value) else copy_cuda_operand(value, value.dtype)
    return value.contiguous()
