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

from oops.runtime.nested import wrap_nested_channels

from .forward_ad import _resolve_gate_negative


def _unpack_gate_features(
    value: NestedTensor,
    features: tuple[int, ...],
    shared_width: int,
    *,
    prepare_values: bool,
    resolve_negative: bool,
    total_rows: int | None = None,
) -> tuple[Tensor, tuple[int, ...], tuple[int, ...], bool]:
    values, ragged, order = value.values(), value.ragged_dims, value.packed_dim_order
    if not prepare_values:
        values = torch.empty((), device=values.device, dtype=values.dtype).expand(values.shape)
    elif resolve_negative and values.device.type in ("cpu", "cuda") and not statically_known_true(values.numel() == 0):
        values = _resolve_gate_negative(values)
    promoted = tuple(axis for axis in features if any(axis == ragged_axis for ragged_axis in ragged))
    if not promoted:
        return values, ragged, order, False
    sizes = value.element_sizes()
    remaining = tuple(axis for axis in ragged if not any(axis == feature for feature in promoted))
    static_span = 1
    for axis in features:
        if not any(axis == packed_axis for packed_axis in promoted):
            static_span *= values.shape[order.index(axis) - len(ragged) + 1]
    span = shared_width // torch.sym_max(static_span, 1)
    rows = _gate_feature_rows(sizes, list(remaining), list(features), shared_width).shape[0]
    if statically_known_true(span > 0):
        torch._check(rows == values.shape[0] // span)
        rows = values.shape[0] // span
    elif total_rows is not None:
        static_rows = prod(values.shape[1:])
        if statically_known_true(static_rows > 0):
            # The other operand still carries the rows hidden by an empty feature axis.
            torch._check(rows == total_rows // static_rows)
            rows = total_rows // static_rows
    prefix = (*remaining, *promoted)
    if prefix != ragged:
        static_axes = order[len(ragged) :]
        static_rows = tuple(axis for axis in static_axes if not any(axis == feature for feature in features))
        static_shape = tuple(values.shape[1 + static_axes.index(axis)] for axis in static_rows)
        widths = (*((1,) * (len(features) - 1)), shared_width)
        target = (*remaining, *static_rows, *features)
        shape = [rows, *static_shape, *widths]
        packed = (
            _GateRepack.apply(values, sizes, list(order), list(target), len(ragged), len(remaining), shape)
            if prepare_values
            else values.new_empty(()).expand(shape)
        )
        return packed, remaining, target, True
    # The projection consumes the flattened head/channel stripe.
    widths = (*((1,) * (len(promoted) - 1)), span)
    return values.reshape(rows, *widths, *values.shape[1:]), remaining, (*prefix, *order[len(ragged) :]), False


def _wrap_nested_gate_output(reference: NestedTensor, values: Tensor, repacked: bool) -> NestedTensor:
    ragged, order = reference.ragged_dims, reference.packed_dim_order
    channel = len(order) - 1
    if not any(axis == channel for axis in ragged):
        return wrap_nested_channels(reference, values)
    sizes = reference.element_sizes(dtype=torch.int64)
    width = values.shape[-1] if repacked else values.shape[1]
    projected = torch.cat((sizes[:, :-1], sizes.new_full((sizes.shape[0], 1), width)), dim=1)
    remaining = tuple(axis for axis in ragged if axis != channel)
    if repacked:
        normalized = (*remaining, *order[len(ragged) :], channel)
        packed = _GateRepack.apply(
            values,
            projected,
            list(normalized),
            list(order),
            len(remaining),
            len(ragged),
            [values.shape[0] * width, *values.shape[1:-1]],
        )
    else:
        packed = values.flatten(0, 1)
    offsets, *levels = _projected_gate_ragged_offsets(projected, list(ragged))
    return NestedTensor.from_packed(
        packed,
        offsets,
        projected,
        permutation=order,
        ragged_dims=ragged,
        ragged_offsets=tuple(levels) if levels else (offsets,),
        batch_first=reference.batch_first,
        padding_value=reference.padding_value,
        mask_value=reference.mask_value,
        outer_size=(*reference.shape[:-1], width),
        validate=False,
        materialize_python_metadata=False,
        mark_dynamic=False,
    )


def _prefix_counts(sizes: Tensor, axes: tuple[int, ...] | list[int]) -> Tensor:
    counts = sizes.new_ones(sizes.shape[0], dtype=torch.int64)
    for axis in axes:
        counts = counts * sizes[:, axis]
    return counts


@torch.library.custom_op("oops::_gate_feature_rows", mutates_args=(), device_types="cpu")
def _gate_feature_rows(sizes: Tensor, rows: list[int], features: list[int], width: int) -> Tensor:
    if not torch.all(_prefix_counts(sizes, features) == width):
        raise ValueError("gate_attention_output requires each element's flattened feature width to match its weight")
    return sizes.new_empty((int(_prefix_counts(sizes, rows).sum().item()), 0))


@_gate_feature_rows.register_fake
def _gate_feature_rows_fake(sizes: Tensor, rows: list[int], features: list[int], width: int) -> Tensor:
    del rows, features, width
    count = torch.library.get_ctx().new_dynamic_size(min=0)
    return sizes.new_empty((count, 0))


@torch.library.custom_op("oops::_gate_repack", mutates_args=())
def _gate_repack(
    values: Tensor,
    sizes: Tensor,
    source: list[int],
    target: list[int],
    source_rank: int,
    target_rank: int,
    shape: list[int],
) -> Tensor:
    elements = sizes.tolist()
    if not elements:
        return values.new_empty(shape)
    permutation = tuple(source.index(axis) for axis in target)
    source_shapes = [tuple(element[axis] for axis in source) for element in elements]
    chunks = values.split([prod(element[:source_rank]) for element in source_shapes], dim=0)
    target_rows = [prod(element[axis] for axis in target[:target_rank]) for element in elements]
    return torch.cat(
        [
            chunk.reshape(element).permute(permutation).reshape(rows, *shape[1:])
            for chunk, element, rows in zip(chunks, source_shapes, target_rows, strict=True)
        ],
        dim=0,
    )


@_gate_repack.register_fake
def _gate_repack_fake(values, sizes, source, target, source_rank, target_rank, shape):
    return values.new_empty(shape)


@torch.compiler.allow_in_graph
class _GateRepack(torch.autograd.Function):
    @staticmethod
    def forward(values, sizes, source, target, source_rank, target_rank, shape):
        return _gate_repack(values, sizes, source, target, source_rank, target_rank, shape)

    @staticmethod
    def setup_context(ctx, inputs, output):
        values, sizes, source, target, source_rank, target_rank, shape = inputs
        ctx.forward_geometry = source, target, source_rank, target_rank, shape
        ctx.reverse_geometry = target, source, target_rank, source_rank, list(values.shape)
        ctx.save_for_backward(sizes)
        ctx.save_for_forward(sizes)

    @staticmethod
    def backward(ctx, gradient):
        (sizes,) = ctx.saved_tensors
        return _GateRepack.apply(gradient, sizes, *ctx.reverse_geometry), None, None, None, None, None, None

    @staticmethod
    def jvp(ctx, direction, *_):
        (sizes,) = ctx.saved_tensors
        return _GateRepack.apply(direction, sizes, *ctx.forward_geometry)


@torch.library.custom_op("oops::_projected_gate_ragged_offsets", mutates_args=(), device_types="cpu")
def _projected_gate_ragged_offsets(sizes: Tensor, ragged: list[int]) -> list[Tensor]:
    rows = _prefix_counts(sizes, ragged)
    offsets = [torch.cat((rows.new_zeros(1), rows.cumsum(0)))]
    if len(ragged) > 1:
        parents = rows.new_ones(rows.shape[0])
        for axis in ragged:
            children = sizes[:, axis].to(torch.int64).repeat_interleave(parents)
            offsets.append(torch.cat((parents.new_zeros(1), children.cumsum(0))))
            parents = parents * sizes[:, axis]
    return offsets


@_projected_gate_ragged_offsets.register_fake
def _projected_gate_ragged_offsets_fake(sizes: Tensor, ragged: list[int]) -> list[Tensor]:
    rows = sizes.shape[0] + 1
    result = [sizes.new_empty((rows,), dtype=torch.int64)]
    if len(ragged) > 1:
        result.append(sizes.new_empty((rows,), dtype=torch.int64))
        for _ in ragged[1:]:
            length = torch.library.get_ctx().new_dynamic_size(min=1)
            result.append(sizes.new_empty((length,), dtype=torch.int64))
    return result
