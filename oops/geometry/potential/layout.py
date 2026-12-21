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

from collections.abc import Sequence


def fast_broadcast_shapes(*shapes: Sequence[int]) -> tuple[int, ...]:
    r"""Resolve a common broadcast shape in pure tuple loops without ``torch._refs`` overhead."""
    if not shapes:
        return ()
    first = tuple(shapes[0])
    if all(tuple(shape) == first for shape in shapes[1:]):
        return first
    max_rank = max(len(shape) for shape in shapes)
    if max_rank == 0:
        return ()
    result = [1] * max_rank
    for shape in shapes:
        offset = max_rank - len(shape)
        for index, extent in enumerate(shape):
            position = offset + index
            current = result[position]
            if extent == current or extent == 1:
                continue
            if current == 1:
                result[position] = extent
            else:
                raise ValueError(f"operands must broadcast to a common shape, got {shapes}")
    return tuple(result)


def aligned_broadcast_strides(
    shape: Sequence[int],
    strides: Sequence[int],
    target_shape: Sequence[int],
) -> tuple[int, ...]:
    r"""Return strides aligned to ``target_shape`` with broadcast/singleton axes set to zero."""
    padding = len(target_shape) - len(shape)
    if padding == 0:
        return tuple(0 if size == 1 else stride for size, stride in zip(shape, strides, strict=True))
    padded_shape = (1,) * padding + tuple(shape)
    padded_strides = (0,) * padding + tuple(strides)
    return tuple(0 if size == 1 else stride for size, stride in zip(padded_shape, padded_strides, strict=True))


def contiguous_strides(shape: Sequence[int]) -> tuple[int, ...]:
    r"""Return row-major contiguous strides for ``shape``."""
    rank = len(shape)
    if rank == 0:
        return ()
    if rank == 1:
        return (1,)
    result = [1] * rank
    running = 1
    for axis in range(rank - 1, -1, -1):
        result[axis] = running
        extent = shape[axis]
        if extent > 1:
            running *= extent
    return tuple(result)


def collapse_joint_layout(
    target_shape: Sequence[int],
    stride_lists: Sequence[Sequence[int]],
) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]:
    r"""Drop singleton target axes and merge jointly contiguous/broadcast adjacent axes."""
    num_tensors = len(stride_lists)
    kept_sizes: list[int] = []
    kept_strides: list[list[int]] = [[] for _ in range(num_tensors)]

    for axis, extent in enumerate(target_shape):
        if extent == 1:
            continue
        current_strides = [stride_lists[tensor_index][axis] for tensor_index in range(num_tensors)]
        if kept_sizes and all(
            kept_strides[tensor_index][-1] == extent * current_strides[tensor_index]
            for tensor_index in range(num_tensors)
        ):
            kept_sizes[-1] *= extent
            for tensor_index in range(num_tensors):
                kept_strides[tensor_index][-1] = current_strides[tensor_index]
        else:
            kept_sizes.append(extent)
            for tensor_index in range(num_tensors):
                kept_strides[tensor_index].append(current_strides[tensor_index])

    if not kept_sizes:
        return (1,), tuple((0,) for _ in range(num_tensors))
    return tuple(kept_sizes), tuple(tuple(strides) for strides in kept_strides)


def collapse_single_layout(shape: Sequence[int], strides: Sequence[int]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    r"""Collapse a single tensor's shape and strides."""
    collapsed_shape, (collapsed_strides,) = collapse_joint_layout(
        shape,
        (aligned_broadcast_strides(shape, strides, shape),),
    )
    return collapsed_shape, collapsed_strides


def classify_nd_reduction_mode(needed: bool, operand_numel: int, total_numel: int) -> int:
    r"""Classify backward reduction mode across any collapsed rank.

    Modes:
        0: disabled
        1: full unreduced contiguous store
        2: scalar ``(1,)`` reduction
        3: partial-broadcast strided atomic accumulation
    """
    if not needed:
        return 0
    if operand_numel == total_numel:
        return 1
    if operand_numel == 1:
        return 2
    return 3
