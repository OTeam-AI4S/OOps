# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
from danling.tensors import NestedTensor
from torch import Tensor


def wrap_nested_channels(reference: NestedTensor, packed: Tensor) -> NestedTensor:
    order = reference.packed_dim_order
    ragged_dims = reference.ragged_dims
    width = packed.shape[order.index(len(order) - 1) - len(ragged_dims) + 1]
    sizes = reference.element_sizes(dtype=torch.int64)
    return NestedTensor.from_packed(
        packed,
        reference.packed_offsets(),
        torch.cat((sizes[:, :-1], sizes.new_full((sizes.shape[0], 1), width)), dim=1),
        permutation=order,
        ragged_dims=ragged_dims,
        ragged_offsets=tuple(reference.ragged_level_offsets(level) for level in range(len(ragged_dims))),
        batch_first=reference.batch_first,
        padding_value=reference.padding_value,
        mask_value=reference.mask_value,
        outer_size=(*reference.shape[:-1], width),
        validate=False,
        materialize_python_metadata=False,
        mark_dynamic=False,
    )


def packed_tail_values(reference: NestedTensor, tail: tuple[int, ...]) -> tuple[Tensor, tuple[int, ...]]:
    source_tail = reference.packed_dim_order[len(reference.ragged_dims) :]
    if source_tail == tail:
        return reference.values(), ()
    axes = (0, *(source_tail.index(axis) + 1 for axis in tail))
    return reference.values().permute(axes), tuple(axes.index(axis) for axis in range(len(axes)))


def rectangular_values(reference: NestedTensor) -> Tensor:
    packed = reference.values()
    order = reference.packed_dim_order
    axes = tuple(range(len(order)))
    if order == axes:
        return packed
    return packed.permute(0, *(order.index(axis) + 1 for axis in axes))


def rectangular_packed_values(reference: NestedTensor, values: Tensor) -> Tensor:
    order = reference.packed_dim_order
    if order == tuple(range(len(order))):
        return values
    return values.permute(0, *(axis + 1 for axis in order))
