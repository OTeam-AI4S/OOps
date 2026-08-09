# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from math import prod

import torch
from danling.tensors import NestedTensor
from torch import Tensor

from .capture import copy_cpu_geometry_to_cuda, needs_capture_safe_copy
from .predicates import is_tracing
from .validation import require_shape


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


def packed_pair_prefix(reference: NestedTensor, prefix_rank: int) -> int:
    r"""Count consecutive leading packed axes, including when both token axes are static."""
    for level, axis in enumerate(reference.ragged_dims):
        if level >= prefix_rank or axis != level:
            return level
    return len(reference.ragged_dims)


def flatten_packed_prefix(value: NestedTensor, levels: int) -> NestedTensor:
    r"""View leading packed groups as samples. Only the CPU row table changes."""
    if value.ragged_dims[:levels] != tuple(range(levels)):
        raise ValueError("packed prefixes must precede token axes")
    values = value.values()
    splits = tuple(value.ragged_level_offsets(i) for i in range(levels, len(value.ragged_dims)))
    if splits:
        offsets = splits[0]
        for level in splits[1:]:
            offsets = level.index_select(0, offsets)
        count = offsets.shape[0] - 1
    else:
        count = values.shape[0]
        offsets = torch.arange(count + 1, device="cpu")
    sizes = value.element_sizes(dtype=torch.long)
    counts = sizes[:, :levels].prod(1)
    groups = torch.repeat_interleave(sizes[:, levels:], counts, dim=0, output_size=count)
    return NestedTensor.from_packed(
        values,
        offsets,
        groups,
        permutation=tuple(axis - levels for axis in value.packed_dim_order[levels:]),
        ragged_dims=tuple(axis - levels for axis in value.ragged_dims[levels:]),
        ragged_offsets=splits,
        outer_size=(count, *value.shape[levels + 1 :]),
        validate=False,
        materialize_python_metadata=False,
        mark_dynamic=False,
    )


def require_matching_axes(left: Tensor, right: Tensor, message: str) -> None:
    require_shape(left.shape[0] == right.shape[0], message)
    if is_tracing(left, right):
        torch._assert_async((left == right).all(), message)
    elif not torch.equal(left, right):
        raise ValueError(message)


def flatten_pair_mask(
    mask: NestedTensor, reference: NestedTensor, groups: NestedTensor, levels: int, tail: int
) -> NestedTensor:
    r"""Align mask rows with packed template groups, independent of channel extents."""
    shape = reference.element_sizes(dtype=torch.long)[:, :-tail]
    sizes = mask.element_sizes(dtype=torch.long)
    missing = shape.shape[1] - sizes.shape[1]
    if missing < 0:
        raise ValueError("pair mask has too many prefix axes")
    require_matching_axes(sizes[:, -2:], shape[:, -2:], "pair mask token axes must match")
    if (
        missing == 0
        and mask.ragged_dims[:levels] == tuple(range(levels))
        and not is_tracing(shape, sizes)
        and torch.equal(shape[:, :levels], sizes[:, :levels])
    ):
        return flatten_packed_prefix(mask, levels)

    removed = max(0, levels - missing)
    order = tuple(axis - removed for axis in mask.packed_dim_order if axis >= removed)
    axes = tuple(axis - removed for axis in mask.ragged_dims if axis >= removed)
    splits, row_splits, total = _mask_offsets(groups, len(axes), tail)

    # Static group dimensions follow the packed token rows in storage.
    # Move them next to those rows so one index selects a complete mask entry.
    values = mask.values()
    static = mask.packed_dim_order[len(mask.ragged_dims) :]
    columns = tuple(i + 1 for i, dim in enumerate(static) if dim < removed)
    stride = 1
    if columns:
        values = values.movedim(columns, tuple(range(1, len(columns) + 1)))
        stride = prod(values.shape[1 : len(columns) + 1])
        values = values.flatten(0, len(columns))

    prefix = torch.nn.functional.pad(sizes, (missing, 0), value=1)[:, :levels]
    batch, starts = _mask_starts(mask, shape[:, :levels], prefix, splits, missing, stride)
    # Copy only two integers per group. A broadcast mask can be shared by
    # all templates in one sample and vary by template in another.
    table = torch.stack((splits.diff(), starts - splits[:-1] * stride))
    if needs_capture_safe_copy(values):
        table = copy_cpu_geometry_to_cuda(table, values.device)
    else:
        table = table.to(values.device)
    positions = torch.arange(total, device=values.device) * stride
    positions = positions + torch.repeat_interleave(table[1], table[0], output_size=total)

    batch_axis = 0 if mask.batch_first else 1
    element_shape = (*mask.shape[:batch_axis], *mask.shape[batch_axis + 1 :])
    return NestedTensor.from_packed(
        values.index_select(0, positions),
        splits,
        sizes[batch, removed:],
        permutation=order,
        ragged_dims=axes,
        ragged_offsets=row_splits,
        outer_size=(batch.numel(), *element_shape[removed:]),
        validate=False,
        materialize_python_metadata=False,
        mark_dynamic=False,
    )


def _mask_offsets(groups: NestedTensor, rank: int, tail: int) -> tuple[Tensor, tuple[Tensor, ...], int]:
    if rank == len(groups.ragged_dims):
        rows = tuple(groups.ragged_level_offsets(i) for i in range(rank))
        return groups.packed_offsets(dtype=torch.long), rows, groups.values().shape[0]
    # A constant token grid may be packed on one operand only.
    count, width = groups.shape[0], groups.shape[-tail - 1]
    rows = tuple(torch.arange(count * width**i + 1, device="cpu") * width for i in range(rank))
    cells = width**rank
    return torch.arange(count + 1, device="cpu") * cells, rows, count * cells


def _mask_starts(
    mask: NestedTensor, target: Tensor, prefix: Tensor, splits: Tensor, missing: int, stride: int
) -> tuple[Tensor, Tensor]:
    r"""Map each logical group to its sample and first entry in the source mask."""
    require_matching_axes(torch.where(prefix == 1, target, prefix), target, "pair mask prefixes must broadcast")
    counts = target.prod(1)
    batch = torch.repeat_interleave(counts, output_size=splits.numel() - 1)
    local = torch.arange(batch.numel(), device="cpu") - (counts.cumsum(0) - counts)[batch]
    starts = mask.packed_offsets(dtype=torch.long)[batch] * stride
    # Packed prefix axes step over entire token grids. Static axes index
    # columns within each row, even if they precede a packed axis logically.
    prefix = prefix[batch]
    rows = splits.diff()
    steps: dict[int, Tensor] = {}
    step = torch.ones_like(starts)
    for dim in reversed(mask.packed_dim_order):
        axis = dim + missing
        if axis < target.shape[1]:
            steps[axis] = step * rows if dim in mask.ragged_dims else step
            step = step * prefix[:, axis]
    for axis in reversed(range(missing, target.shape[1])):
        extent = target[:, axis][batch]
        starts = starts + local.remainder(extent).remainder(prefix[:, axis]) * steps[axis]
        local = torch.div(local, extent, rounding_mode="floor")
    return batch, starts
