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

import torch
from danling.tensors import NestedTensor
from torch import Tensor
from torch.utils._python_dispatch import is_in_torch_dispatch_mode

from oops.runtime import functorch_transforms_active, is_compiling

from .packed import _shape_only_attention_view


def _canonical_nested_pair_bias(
    query: NestedTensor, key: NestedTensor, bias: NestedTensor, *, prepare_values: bool = True
) -> tuple[Tensor, Tensor | None]:
    if bias.dim() not in (4, 5):
        raise ValueError("pair_bias_attention nested bias must have (H, Q, K) or (S, H, Q, K) elements")
    packed_values = bias.values()
    stored_values = packed_values.numel()
    inputs = query.element_sizes(), key.element_sizes(), bias.element_sizes(), bias.packed_offsets(dtype=torch.int64)
    order, ragged_rank = bias.packed_dim_order, len(bias.ragged_dims)
    eager_layout = (
        not is_compiling()
        and not is_in_torch_dispatch_mode()
        and not functorch_transforms_active()
        and all(type(tensor) is Tensor and tensor.device.type == "cpu" for tensor in inputs)
        and type(stored_values) is int
    )
    if eager_layout and sum(tensor.numel() for tensor in inputs) <= 8192:
        metadata = tuple((tuple(tensor.shape), tuple(tensor.reshape(-1).tolist())) for tensor in inputs)
        layout, full_pair = _cached_nested_pair_bias_layout(metadata, stored_values, order, ragged_rank)
    else:
        layout = _nested_pair_bias_layout(*inputs, stored_values, list(order), ragged_rank)
        full_pair = eager_layout and bool(layout[-1, 0])
    if full_pair and (order, ragged_rank) in (((1, 2, 0), 2), ((2, 3, 0, 1), 2)):
        return (packed_values.unsqueeze(1) if len(order) == 3 else packed_values), None
    if not prepare_values:
        packed_values = _shape_only_attention_view(packed_values)
    return packed_values.reshape(-1, 1, 1), layout


@torch.library.custom_op(
    "oops::_nested_pair_bias_layout",
    mutates_args=(),
    device_types="cpu",
    schema="(Tensor query_sizes, Tensor key_sizes, Tensor bias_sizes, Tensor offsets, "
    "SymInt stored_values, int[] order, int ragged_rank) -> Tensor",
)
def _nested_pair_bias_layout(
    query_sizes: Tensor,
    key_sizes: Tensor,
    bias_sizes: Tensor,
    offsets: Tensor,
    stored_values: int,
    order: list[int],
    ragged_rank: int,
) -> Tensor:
    if key_sizes.shape[0] != query_sizes.shape[0]:
        raise ValueError("pair_bias_attention query and key must contain the same number of samples")
    if bias_sizes.shape[0] != query_sizes.shape[0]:
        raise ValueError("pair_bias_attention pair_bias must contain one element per query sample")
    rank = bias_sizes.shape[1]
    groups = query_sizes[:, 0] if query_sizes.shape[1] == 4 else torch.ones_like(query_sizes[:, 0])
    expected = torch.stack((groups, query_sizes[:, -3], query_sizes[:, -2], key_sizes[:, -2]), dim=1)
    logical_sizes = bias_sizes if rank == 4 else torch.cat((torch.ones_like(groups[:, None]), bias_sizes), dim=1)
    if not torch.all((logical_sizes == 1) | (logical_sizes == expected)):
        raise ValueError("pair_bias_attention pair_bias group, head, query and key axes must match or be singleton")
    packed = bias_sizes[:, order[:ragged_rank]].prod(dim=1)
    if offsets.numel() != logical_sizes.shape[0] + 1 or offsets[0] != 0 or not torch.equal(offsets.diff(), packed):
        raise ValueError("pair_bias_attention pair_bias packing must match its element sizes")
    sizes_in_order = bias_sizes[:, order]
    spans = torch.cumprod(sizes_in_order.flip((1,)), dim=1).flip((1,))
    numel = spans[:, 0]
    starts = torch.cat((numel.new_zeros(1), numel.cumsum(0)))
    if starts[-1] != stored_values:
        raise ValueError("pair_bias_attention pair_bias packed values do not match its element sizes")
    strides = torch.cat((spans[:, 1:], torch.ones_like(spans[:, :1])), dim=1)[
        :, [order.index(axis) for axis in range(rank)]
    ]
    if rank == 3:
        strides = torch.cat((torch.zeros_like(groups[:, None]), strides), dim=1)
    strides = torch.where(logical_sizes == 1, 0, strides)
    # Columns hold the offset, four owned extents and four strides in logical axis order.
    rows = torch.cat((starts[:-1, None], logical_sizes, strides), dim=1)
    terminal = rows.new_zeros((1, 9))
    terminal[0, 0] = int(torch.equal(logical_sizes[:, 2:], expected[:, 2:]))
    return torch.cat((rows, terminal), dim=0)


@_nested_pair_bias_layout.register_fake
def _nested_pair_bias_layout_fake(query_sizes, key_sizes, bias_sizes, offsets, stored_values, order, ragged_rank):
    return offsets.new_empty((query_sizes.shape[0] + 1, 9))


@lru_cache(maxsize=128)
@torch.inference_mode(False)
def _cached_nested_pair_bias_layout(metadata, stored_values, order, ragged_rank):
    inputs = [torch.tensor(values, dtype=torch.int64, device="cpu").reshape(shape) for shape, values in metadata]
    layout = _nested_pair_bias_layout(*inputs, stored_values, list(order), ragged_rank)
    return layout, bool(layout[-1, 0])
