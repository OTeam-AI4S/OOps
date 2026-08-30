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

from oops.runtime.capture import copy_cpu_geometry_to_cuda, needs_capture_safe_copy

from .triton.layout import _align_continuous_features

_NESTED_CATEGORICAL_MSA_METADATA_SCHEMA = (
    "(Tensor token_sizes, Tensor[] token_levels, Tensor token_packed, SymInt[] token_shape, int[] token_order, "
    "Tensor continuous_sizes, Tensor[] continuous_levels, Tensor continuous_packed, "
    "SymInt[] continuous_shape, int[] continuous_order) -> Tensor"
)


@torch.library.custom_op(
    "oops::_validate_nested_categorical_msa_projection_metadata",
    mutates_args=(),
    device_types="cpu",
    schema=_NESTED_CATEGORICAL_MSA_METADATA_SCHEMA,
)
def _validate_nested_categorical_msa_projection_metadata(
    token_sizes: Tensor,
    token_levels: list[Tensor],
    token_packed: Tensor,
    token_shape: list[int],
    token_order: list[int],
    continuous_sizes: Tensor,
    continuous_levels: list[Tensor],
    continuous_packed: Tensor,
    continuous_shape: list[int],
    continuous_order: list[int],
) -> Tensor:
    _validate_offset_metadata("token packed", token_packed)
    _validate_offset_metadata("continuous packed", continuous_packed)
    batch_size = token_packed.numel() - 1
    _validate_element_size_metadata("tokens", token_sizes, batch_size, len(token_order))
    _validate_element_size_metadata("continuous", continuous_sizes, batch_size, len(continuous_order))
    if not bool(torch.all(continuous_sizes[:, -1] == 2)):
        raise ValueError("categorical_msa_projection continuous element feature dimension must be 2")
    if not torch.equal(token_sizes, continuous_sizes[:, :-1]):
        raise ValueError("categorical_msa_projection tokens and continuous must have the same layout per sample")
    if bool(torch.any(token_sizes < 0)):
        raise ValueError("categorical_msa_projection token element sizes must be non-negative")
    for offsets in token_levels:
        _validate_offset_metadata("token ragged", offsets)
    for offsets in continuous_levels:
        _validate_offset_metadata("continuous ragged", offsets)
    _validate_packed_geometry(token_sizes, token_levels, token_packed, token_shape, token_order)
    if len(token_levels) == len(continuous_levels) and continuous_order == [*token_order, len(token_order)]:
        if not torch.equal(token_packed, continuous_packed) or any(
            not torch.equal(tokens, continuous)
            for tokens, continuous in zip(token_levels, continuous_levels, strict=True)
        ):
            raise ValueError("categorical_msa_projection tokens and continuous must have matching ragged offsets")
    else:
        _validate_packed_geometry(
            continuous_sizes, continuous_levels, continuous_packed, continuous_shape, continuous_order
        )
        for packed_dim, axis in enumerate(continuous_order[len(continuous_levels) :], start=1):
            if axis == len(token_order) and continuous_shape[packed_dim] != 2:
                raise ValueError("categorical_msa_projection continuous feature axis must have size two")
    return torch.ones((), dtype=torch.bool, device=token_packed.device)


def _align_continuous_values(tokens: NestedTensor, continuous: NestedTensor, channels: int) -> Tensor:
    token_values = tokens.values()
    features = continuous.values()
    shape = (*token_values.shape, 2)
    if not token_values.is_cuda:
        return features.reshape(shape)

    device = token_values.device
    token_order = tokens.packed_dim_order
    feature_order = continuous.packed_dim_order
    metadata_device = None if needs_capture_safe_copy(token_values) else device
    sizes = continuous.element_sizes(device=metadata_device, dtype=torch.int64)
    token_offsets = tokens.packed_offsets(device=metadata_device, dtype=torch.int64)
    feature_offsets = continuous.packed_offsets(device=metadata_device, dtype=torch.int64)
    if metadata_device is None:
        sizes = copy_cpu_geometry_to_cuda(sizes, device)
        offsets = copy_cpu_geometry_to_cuda(torch.stack((token_offsets, feature_offsets)), device)
        token_offsets, feature_offsets = offsets.unbind()
    live = torch.sym_min(1, token_values.numel()) * torch.sym_min(1, channels)
    return _align_continuous_features(
        features,
        sizes,
        token_offsets,
        feature_offsets,
        list(shape),
        live,
        prod(token_values.shape[1:]),
        prod(features.shape[1:]),
        list(token_order),
        list(feature_order),
    )


def _validate_offset_metadata(name: str, offsets: Tensor) -> None:
    if offsets.device.type != "cpu" or offsets.dtype is not torch.int64 or offsets.dim() != 1:
        raise ValueError(f"categorical_msa_projection {name} offsets must be a one-dimensional CPU int64 tensor")
    if offsets.numel() == 0:
        raise ValueError(f"categorical_msa_projection {name} offsets must include the initial zero")
    if int(offsets[0]) != 0:
        raise ValueError(f"categorical_msa_projection {name} offsets must start at zero")


def _validate_element_size_metadata(name: str, element_sizes: Tensor, batch_size: int, element_rank: int) -> None:
    if (
        element_sizes.device.type != "cpu"
        or element_sizes.dtype is not torch.int64
        or element_sizes.dim() != 2
        or element_sizes.shape != (batch_size, element_rank)
    ):
        raise ValueError(
            f"categorical_msa_projection {name} element sizes must be a "
            f"(batch_size, {element_rank}) CPU int64 tensor"
        )


def _validate_packed_geometry(
    sizes: Tensor, levels: list[Tensor], offsets: Tensor, shape: list[int], order: list[int]
) -> None:
    static_dims = order[len(levels) :]
    if len(shape) != len(static_dims) + 1:
        raise ValueError("categorical_msa_projection packed values must match the declared layout")
    if static_dims and not bool(torch.all(sizes[:, static_dims] == sizes.new_tensor(shape[1:]))):
        raise ValueError("categorical_msa_projection static element sizes must match packed values")
    if int(offsets[-1]) != shape[0]:
        raise ValueError("categorical_msa_projection offsets do not cover the packed values")

    prefix_counts = None
    rows = offsets.numel() - 1
    for axis, level_offsets in zip(order, levels):
        if level_offsets.numel() != rows + 1:
            raise ValueError("categorical_msa_projection ragged offsets must cover the previous level")
        lengths = sizes[:, axis]
        target_lengths = (
            lengths if prefix_counts is None else torch.repeat_interleave(lengths, prefix_counts, output_size=rows)
        )
        if not torch.equal(level_offsets.diff(), target_lengths):
            raise ValueError("categorical_msa_projection ragged offsets must match element sizes")
        prefix_counts = lengths if prefix_counts is None else prefix_counts * lengths
        rows = int(level_offsets[-1])
    if prefix_counts is None:
        prefix_counts = offsets.new_ones(rows)
    if rows != shape[0] or not torch.equal(offsets.diff(), prefix_counts):
        raise ValueError("categorical_msa_projection packed offsets must match element sizes")


@torch.library.register_fake(_validate_nested_categorical_msa_projection_metadata)
def _validate_nested_categorical_msa_projection_metadata_fake(
    token_sizes: Tensor,
    token_levels: list[Tensor],
    token_packed: Tensor,
    token_shape: list[int],
    token_order: list[int],
    continuous_sizes: Tensor,
    continuous_levels: list[Tensor],
    continuous_packed: Tensor,
    continuous_shape: list[int],
    continuous_order: list[int],
) -> Tensor:
    del token_sizes, token_levels, token_shape, token_order
    del continuous_sizes, continuous_levels, continuous_packed, continuous_shape, continuous_order
    return torch.empty((), dtype=torch.bool, device=token_packed.device)
