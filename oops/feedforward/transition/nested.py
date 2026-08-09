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

import torch
from danling.tensors import NestedTensor
from torch import Tensor

from oops.runtime import is_tracing, require_no_forward_mode
from oops.runtime.capture import copy_cpu_geometry_to_cuda, needs_capture_safe_copy

from .dense import _transition_dense


def _transition_nested(
    input: NestedTensor,
    weights: tuple[Tensor, ...],
    input_norm_eps: float,
) -> NestedTensor:
    if any(isinstance(weight, NestedTensor) for weight in weights):
        raise ValueError("transition NestedTensor input requires dense shared weights")
    channel_dim = input.dim() - 2
    if channel_dim < 0:
        raise ValueError("transition input requires a final feature dimension")
    input_norm_weight = weights[0]
    source = input.values()
    physical_axis = input.packed_dim_order.index(channel_dim)
    ragged_rank = len(input.ragged_dims)
    ragged_channel = physical_axis < ragged_rank
    if ragged_channel:
        if input_norm_weight.ndim != 1:
            raise ValueError("input_norm_weight must have rank 1")
        packed, indices = _unpack_channels(input, source, input_norm_weight.shape[0])
    else:
        packed = source
        channel_axis = physical_axis - ragged_rank + 1
        if channel_axis != packed.ndim - 1:
            packed = packed.movedim(channel_axis, -1)
        indices = None
    output = _transition_dense(packed, weights, input_norm_eps)
    if ragged_channel:
        output = _repack_channels(output, source, indices)
    elif channel_axis != output.ndim - 1:
        output = output.movedim(-1, channel_axis)
    return input.packed_like(output)


def _unpack_channels(input: NestedTensor, packed: Tensor, channels: int) -> tuple[Tensor, Tensor | None]:
    ragged_dims = input.ragged_dims
    channel_dim = input.dim() - 2
    sizes = input.element_sizes()
    width_matches = (sizes[:, channel_dim] == channels).all()
    message = "transition requires each element's final feature width to match the shared weights"
    if is_tracing(width_matches):
        torch._assert_async(width_matches, message)
    elif not width_matches:
        raise ValueError(message)
    divisor = torch.sym_max(channels, 1)
    rows = packed.shape[0] // divisor
    following_dims = ragged_dims[ragged_dims.index(channel_dim) + 1 :]
    if not following_dims:
        return packed.reshape(rows, channels, *packed.shape[1:]).movedim(1, -1), None

    device = packed.device
    metadata_device = None if needs_capture_safe_copy(packed) else device
    device_sizes = input.element_sizes(device=metadata_device, dtype=torch.int64)
    offsets = input.packed_offsets(device=metadata_device, dtype=torch.int64)
    if metadata_device is None:
        device_sizes = copy_cpu_geometry_to_cuda(device_sizes, device)
        offsets = copy_cpu_geometry_to_cuda(offsets, device)
    following_sizes = device_sizes[:, following_dims[0]]
    for dim in following_dims[1:]:
        following_sizes = following_sizes * device_sizes[:, dim]
    offsets = offsets // divisor
    positions = torch.arange(rows, device=device)
    owner = torch.searchsorted(offsets[1:], positions, right=True)
    begin = offsets[owner]
    minor = following_sizes[owner]
    major, within = (positions - begin) // minor, (positions - begin) % minor
    channel = torch.arange(channels, device=packed.device)
    indices = begin[:, None] * channels + (major[:, None] * channels + channel) * minor[:, None] + within[:, None]
    require_no_forward_mode("transition", packed)
    values = _GatherPackedChannels.apply(packed, indices.flatten()).reshape(rows, channels, *packed.shape[1:])
    return values.movedim(1, -1), indices


def _repack_channels(output: Tensor, packed: Tensor, indices: Tensor | None) -> Tensor:
    values = output.movedim(-1, 1).reshape(packed.shape)
    if indices is None:
        return values
    return torch.empty_like(values).index_copy_(0, indices.flatten(), values)


class _GatherPackedChannels(torch.autograd.Function):
    generate_vmap_rule = True

    @staticmethod
    def forward(values, indices):
        return values.index_select(0, indices)

    @staticmethod
    def setup_context(ctx, inputs, output):
        values, indices = inputs
        ctx.input_shape = values.shape
        ctx.save_for_backward(indices)

    @staticmethod
    def backward(ctx, upstream):
        (indices,) = ctx.saved_tensors
        # The layout permutation visits every packed row exactly once.
        return upstream.new_empty(ctx.input_shape).index_copy_(0, indices, upstream), None
