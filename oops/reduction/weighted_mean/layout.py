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
from torch._dynamo.comptime import comptime
from torch.fx.experimental.symbolic_shapes import has_free_unbacked_symbols, statically_known_true

from oops.runtime import broadcast_shapes, is_compiling, is_tracing, require_broadcast_axes, restore_compact_view

STATS_WIDTH = 2


def _output_dtype(values: Tensor, weights: Tensor) -> torch.dtype:
    return torch.promote_types(values.dtype, weights.dtype) if weights.is_floating_point() else values.dtype


def _work_dtype(values: Tensor, weights: Tensor) -> torch.dtype:
    return torch.float64 if values.dtype == torch.float64 or weights.dtype == torch.float64 else torch.float32


def _is_signed_integer_weight(weights: Tensor) -> bool:
    return weights.dtype in (torch.int8, torch.int16, torch.int32, torch.int64)


def _dense_stats_shape(shape: tuple[int, ...], *, rows: int | None = None) -> tuple[int, ...]:
    row_live = prod(torch.sym_min(size, 1) for size in shape[:-1]) if rows is None else torch.sym_min(rows, 1)
    width = STATS_WIDTH * torch.sym_min(shape[-1], 1) * row_live
    return (*shape[:-1], width)


def _weight_gradient_live(weights: Tensor, live: int, axis: int = -1) -> int:
    # A coefficient shared over observations cancels in the weighted ratio.
    return torch.sym_min(live, abs(weights.shape[axis] - 1)) if weights.ndim else 0


def _restore_adjoint(gradient: Tensor | None, shape: tuple[int, ...], live: int) -> Tensor | None:
    if gradient is None or statically_known_true(live == 1):
        return gradient
    return restore_compact_view(gradient, shape, live)


def _broadcast_operands(values: Tensor, weights: Tensor) -> tuple[Tensor, Tensor]:
    negative_values, negative_weights = values.is_neg(), weights.is_neg()
    # Broadcast physical views so Negative dispatch cannot copy logical observations.
    values, weights = torch.broadcast_tensors(
        torch._neg_view(values) if negative_values else values,
        torch._neg_view(weights) if negative_weights else weights,
    )
    return (
        torch._neg_view(values) if negative_values else values,
        torch._neg_view(weights) if negative_weights else weights,
    )


def _uniform_observation_weights(weights: Tensor, offsets: Tensor | None, order: list[int]) -> bool:
    return statically_known_true(_packed_weight_gradient_live(weights, offsets, order, 1) == 0)


def _packed_weight_gradient_live(weights: Tensor, offsets: Tensor | None, order: list[int], live: int) -> int:
    if offsets is None:
        return _weight_gradient_live(weights, live)
    if not order:
        return 0
    ragged_rank = len(order) + 1 - weights.ndim
    axis = order.index(len(order) - 1)
    return live if axis < ragged_rank else _weight_gradient_live(weights, live, 1 + axis - ragged_rank)


def _unpack(
    values: Tensor, boundaries: list[int], sizes: list[list[int]], order: tuple[int, ...], ragged_rank: int
) -> tuple[Tensor, ...]:
    inverse = tuple(order.index(dim) for dim in range(len(order)))
    if not ragged_rank:
        return tuple(sample.permute(inverse) for sample in values.unbind(0))
    return tuple(
        values[start:end].unflatten(0, tuple(shape[dim] for dim in order[:ragged_rank])).permute(inverse)
        for start, end, shape in zip(boundaries[:-1], boundaries[1:], sizes, strict=True)
    )


def _samples(
    values: Tensor, offsets: Tensor | None, sizes: Tensor | None, order: list[int], rank: int, batch: int
) -> tuple[Tensor, ...]:
    if offsets is not None:
        assert sizes is not None
        if offsets.numel() != batch + 1:
            raise ValueError("weighted_mean nested batch sizes disagree")
        ragged_rank = len(order) + 1 - values.ndim
        return _unpack(values, offsets.tolist(), sizes.tolist(), tuple(order), ragged_rank)
    if values.ndim == rank + 1:
        return tuple(values[0 if values.shape[0] == 1 else i] for i in range(batch))
    return (values,) * batch


def _aligned_ragged(values: Tensor, order: list[int], rank: int) -> tuple[int, ...]:
    ragged_rank = len(order) + 1 - values.ndim if order else 0
    return tuple(axis + rank - len(order) for axis in order[:ragged_rank])


def _check_ragged_lengths(
    x: Tensor, w: Tensor, x_ragged: tuple[int, ...], w_ragged: tuple[int, ...], rank: int
) -> None:
    x_shape = (1,) * (rank - x.ndim) + tuple(x.shape)
    w_shape = (1,) * (rank - w.ndim) + tuple(w.shape)
    for axis in set(x_ragged) | set(w_ragged):
        a, b = x_shape[axis], w_shape[axis]
        a_ragged, b_ragged = axis in x_ragged, axis in w_ragged
        if axis == rank - 1:
            if a_ragged and b_ragged and a != b:
                raise ValueError("weighted_mean nested observation lengths disagree")
            continue
        if a != b and ((a_ragged and b_ragged) or (a_ragged and b != 1) or (b_ragged and a != 1)):
            if a_ragged and b_ragged:
                raise ValueError("weighted_mean nested sample lengths disagree")
            raise ValueError("weighted_mean broadcasting cannot expand nested sample lengths")


def _output_order(output_ragged: list[int] | tuple[int, ...], rank: int) -> tuple[int, ...]:
    return (*output_ragged, *(axis for axis in range(rank - 1) if all(axis != tracked for tracked in output_ragged)))


def _output_layout(
    values: Tensor | NestedTensor, weights: Tensor | NestedTensor, vx: Tensor, wx: Tensor, rank: int, batch: int
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], int | None]:
    row_sources = []
    ragged_sizes: dict[int, int] = {}
    logical_shapes = []
    for operand, packed in ((values, vx), (weights, wx)):
        if isinstance(operand, NestedTensor):
            order = operand.packed_dim_order
            ragged = operand.ragged_dims
            if is_compiling():
                for axis in (*ragged, *order):
                    comptime.force_static(axis)
            pad = rank - len(order)
            batch_axis = 0 if operand.batch_first or operand.ndim < 2 else 1
            logical = list(operand.shape)
            logical.pop(batch_axis)
            for axis in ragged:
                if axis < len(order) - 1:
                    ragged_sizes.setdefault(axis + pad, logical[axis])
            retained = tuple(dim for dim in range(rank - 1) if any(dim == axis + pad for axis in ragged))
            row_sources.append((retained, operand, packed, ragged))
            static = order[len(ragged) :]
            shape = [1] * rank
            for index, axis in enumerate(static, start=1):
                shape[pad + axis] = packed.shape[index]
        else:
            if packed.ndim == rank + 1:
                require_broadcast_axes(
                    packed.shape[:1], (batch,), "weighted_mean dense and nested batch dimensions disagree"
                )
            shape = [1] * (rank - min(rank, packed.ndim)) + list(packed.shape[-rank:])
        logical_shapes.append(shape)
    ragged = tuple(sorted(ragged_sizes))
    static = tuple(axis for axis in range(rank - 1) if axis not in ragged_sizes)
    symbolic = is_tracing(vx, wx) and (has_free_unbacked_symbols(vx) or has_free_unbacked_symbols(wx))
    prefix = broadcast_shapes(*(tuple(shape[axis] for axis in static) for shape in logical_shapes), symbolic=symbolic)
    shape = [1] * (rank - 1)
    for axis, extent in ragged_sizes.items():
        shape[axis] = extent
    for axis, extent in zip(static, prefix, strict=True):
        shape[axis] = extent
    rows = None
    if ragged:
        for retained, operand, packed, axes in row_sources:
            if retained != ragged:
                continue
            observation = operand.dim() - 2
            if all(axis != observation for axis in axes):
                rows = packed.shape[0]
                break
            if axes[-1] == observation:
                rows = operand.ragged_level_offsets(-1).shape[0] - 1
                break
    return ragged, prefix, tuple(shape), rows


def _wrap_output(
    values: Tensor, sizes: Tensor, ragged: tuple[int, ...], shape: tuple[int, ...], batch_first: bool
) -> Tensor | NestedTensor:
    if not ragged:
        return values if batch_first or values.ndim == 1 else values.transpose(0, 1)

    zero = sizes.new_zeros(1)
    counts = sizes[:, list(ragged)].prod(dim=1)
    offsets = torch.cat((zero, counts.cumsum(0)))
    levels = None
    if len(ragged) > 1:
        if statically_known_true(sizes.shape[0] == 0):
            levels = (zero,) * len(ragged)
        else:
            parents = sizes.new_ones(sizes.shape[0])
            lengths = []
            for axis in ragged:
                widths = sizes[:, axis]
                lengths.append(torch.cat((zero, torch.repeat_interleave(widths, parents).cumsum(0))))
                parents = parents * widths
            levels = tuple(lengths)
    order = _output_order(ragged, len(shape) + 1)
    outer_size = list(shape)
    outer_size.insert(0 if batch_first else 1, sizes.shape[0])
    return NestedTensor.from_packed(
        values,
        offsets,
        sizes,
        permutation=order,
        ragged_dims=ragged,
        batch_first=batch_first,
        outer_size=tuple(outer_size),
        ragged_offsets=levels,
        validate=False,
        materialize_python_metadata=False,
        mark_dynamic=False,
    )
