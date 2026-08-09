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
from danling.tensors import NestedTensor
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.utils._python_dispatch import is_in_torch_dispatch_mode

from oops.attention.flash import MASK_KEY, MASK_PAIR
from oops.runtime import functorch_transforms_active, is_compiling

from .packed import _cached_pair_bias_metadata, _metadata_cache_key

_INFER_MASK_AXIS = -1


def _resolve_packed_mask_layout(
    query: NestedTensor, key: NestedTensor, mask: NestedTensor, num_heads: int
) -> tuple[Tensor, Tensor, int] | None:
    ragged = mask.ragged_dims
    implicit_group = query.ndim == 4
    ragged_rank = len(ragged)
    axes: tuple[int, ...]
    if all(axis >= mask.ndim - 3 for axis in ragged):
        # Declaring Q or K ragged changes storage, not the logical mask axes.
        if mask.ndim == 5:
            axes = (0, 1, 2, 3)
        elif mask.ndim == 4:
            axes = (1 if implicit_group else 0, 2, 3)
        elif mask.ndim == 3 and implicit_group:
            axes = (_INFER_MASK_AXIS, 3)
        else:
            return None
    elif implicit_group or 0 not in ragged:
        return None
    elif mask.ndim == 5:
        axes = (0, 1, 2, 3)
    elif mask.ndim == 4:
        if any(axis == 1 for axis in ragged):
            axes = (0, 2, 3)
        else:
            middle_extent = mask.values().shape[mask.packed_dim_order[ragged_rank:].index(1) + 1]
            key_mask = statically_known_true(middle_extent == 1) or statically_known_true(middle_extent == num_heads)
            axes = (0, 1 if key_mask else _INFER_MASK_AXIS, 3)
    else:
        return None
    values, order = mask.values(), mask.packed_dim_order
    tensors = (
        query.element_sizes(dtype=torch.int64),
        key.element_sizes(dtype=torch.int64),
        mask.element_sizes(dtype=torch.int64),
        mask.packed_offsets(dtype=torch.int64),
    )
    shape = tuple(values.shape)
    extra = shape, order, axes, ragged_rank
    metadata = (
        _metadata_cache_key(tensors)
        if not is_compiling()
        and not is_in_torch_dispatch_mode()
        and not functorch_transforms_active()
        and all(type(value) is int for value in shape)
        else None
    )
    if metadata is None:
        table = _packed_mask_layout(*tensors, *extra)
    else:
        table = _cached_pair_bias_metadata(_packed_mask_layout, metadata, extra)
    # Pair addressing also represents a key mask when its query stride is zero.
    return values, table, MASK_KEY if axes == (0, 1, 3) else MASK_PAIR


@torch.library.custom_op(
    "oops::_packed_pair_bias_mask_layout",
    mutates_args=(),
    device_types="cpu",
    schema=(
        "(Tensor query_sizes, Tensor key_sizes, Tensor mask_sizes, Tensor offsets, "
        "SymInt[] shape, int[] order, int[] axes, int ragged_rank) -> Tensor"
    ),
)
def _packed_mask_layout(
    query_sizes: Tensor,
    key_sizes: Tensor,
    mask_sizes: Tensor,
    offsets: Tensor,
    shape: list[int],
    order: list[int],
    axes: list[int],
    ragged_rank: int,
) -> Tensor:
    if query_sizes.shape[0] != key_sizes.shape[0] or mask_sizes.shape[0] != query_sizes.shape[0]:
        raise ValueError("pair_bias_attention nested mask must contain one element per query/key sample")
    groups = query_sizes[:, 0] if query_sizes.shape[1] == 4 else torch.ones_like(query_sizes[:, 0])
    expected = torch.stack((groups, query_sizes[:, -3], query_sizes[:, -2], key_sizes[:, -2]), dim=1)
    if axes[0] == _INFER_MASK_AXIS:
        # Without groups, (Q, K) takes precedence over the shorthand (H, K).
        pair = bool(torch.all((mask_sizes[:, 0] == 1) | (mask_sizes[:, 0] == expected[:, 2])))
        axes = [2 if pair else 1, 3]
    elif axes[1] == _INFER_MASK_AXIS:
        middle = mask_sizes[:, 1]
        key_mask = bool(torch.all((middle == 1) | (middle == expected[:, 1])))
        axes = [0, 1 if key_mask else 2, 3]
    logical = expected.new_ones(expected.shape)
    logical[:, axes] = mask_sizes
    if not torch.equal(logical[:, -1], expected[:, -1]) or not torch.all(
        (logical[:, :-1] == 1) | (logical[:, :-1] == expected[:, :-1])
    ):
        raise ValueError(
            "pair_bias_attention nested mask group, head and query axes must match or be singleton; keys must match"
        )
    packed = mask_sizes[:, order]
    cells = packed[:, :ragged_rank].prod(dim=1)
    if (
        offsets.shape != (query_sizes.shape[0] + 1,)
        or offsets[0] != 0
        or offsets[-1] != shape[0]
        or not torch.equal(offsets.diff(), cells)
    ):
        raise ValueError("pair_bias_attention nested mask packed offsets must match its element sizes")
    tail = packed[:, ragged_rank:]
    if not torch.all(tail == tail.new_tensor(shape[1:])):
        raise ValueError("pair_bias_attention nested mask static axes must match its packed values")
    # Compute row-major steps per sample, including a fully static packed tail.
    spans = packed.flip(1).cumprod(dim=1).flip(1)
    physical = torch.cat((spans[:, 1:], torch.ones_like(spans[:, :1])), dim=1)
    logical_strides = expected.new_zeros(expected.shape)
    logical_strides[:, [axes[axis] for axis in order]] = physical
    # A singleton has zero address stride even if the packed view stores it consecutively.
    logical_strides = torch.where(logical == 1, 0, logical_strides)
    rows = torch.cat((offsets[:-1, None] * prod(shape[1:]), logical_strides), dim=1)
    return torch.cat((rows, rows.new_zeros((1, 5))), dim=0)


@_packed_mask_layout.register_fake
def _packed_mask_layout_fake(query_sizes, key_sizes, mask_sizes, offsets, shape, order, axes, ragged_rank):
    return offsets.new_empty((query_sizes.shape[0] + 1, 5))
