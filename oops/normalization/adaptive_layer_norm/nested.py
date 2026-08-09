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

from collections.abc import Callable
from math import prod

import torch
from danling.tensors import NestedTensor
from torch import Tensor
from torch._dynamo.comptime import comptime
from torch._subclasses.fake_tensor import maybe_get_fake_mode
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    compact_shape,
    is_compiling,
    is_external_fake,
    require_cuda,
    require_same_device,
    restore_compact_view,
    unsupported,
)
from oops.runtime.capture import copy_cpu_geometry_to_cuda, needs_capture_safe_copy

from .dense import _adaptive_layer_norm_dense, _check_shapes, _empty_output, _validate_dtype
from .triton import _resolve_adaptive_layer_norm_precisions


def _adaptive_layer_norm_nested(
    input: NestedTensor,
    conditioning: NestedTensor,
    conditioning_projection_weight: Tensor,
    conditioning_scale_bias: Tensor,
    conditioning_norm_weight: Tensor | None,
    input_norm_eps: float,
    conditioning_norm_eps: float,
) -> NestedTensor:
    input_layout = _packed_layout(input)
    conditioning_layout = _packed_layout(conditioning)
    parameters = (conditioning_projection_weight, conditioning_scale_bias, conditioning_norm_weight)
    if any(isinstance(parameter, NestedTensor) for parameter in parameters if parameter is not None):
        raise ValueError(
            "adaptive_layer_norm NestedTensor inputs require dense projection and normalization parameters"
        )
    if input.dim() < 2 or conditioning.dim() < 2:
        raise ValueError("adaptive_layer_norm nested elements must include a feature axis")
    if input.dim() != conditioning.dim():
        raise ValueError("adaptive_layer_norm nested input and conditioning elements must have the same rank")
    element_rank = input.dim() - 1
    final_dim = element_rank - 1
    original_input_values = input_values = input.values()
    conditioning_values = conditioning.values()
    input_sizes = input.element_sizes(dtype=torch.int64)
    conditioning_sizes = conditioning.element_sizes(dtype=torch.int64)
    validation = _validate_nested_adaptive_layer_norm_metadata(input_sizes, conditioning_sizes)
    compiling = is_compiling()
    if compiling:
        # Keep the CPU validation in the graph with a symbolic integer token.
        torch._check(validation.item() > 0)
    if statically_known_true(input_values.numel() == 0):
        if conditioning_projection_weight.ndim != 2:
            raise ValueError("conditioning_projection_weight must be a matrix")
        hidden_size = _nested_feature_width(input_values, input_sizes, input_layout, conditioning_scale_bias.numel())
        conditioning_size = _nested_feature_width(
            conditioning_values, conditioning_sizes, conditioning_layout, conditioning_projection_weight.shape[1]
        )
        _check_shapes(hidden_size, conditioning_size, *parameters)
        operands = input_values, conditioning_values, *parameters
        dtype = _validate_dtype(operands)
        require_cuda("adaptive_layer_norm", *operands)
        precision, native_state = _resolve_adaptive_layer_norm_precisions(dtype)
        return input.packed_like(_empty_output(operands, dtype, precision, native_state, compiling))

    input_offsets = conditioning_offsets = restore_features = None
    packed_input_features = input_layout[1].index(final_dim) < len(input_layout[0])
    if packed_input_features:
        input_values, input_layout, input_offsets, restore_features = _unpack_nested_features(
            input, input_values, input_layout, conditioning_scale_bias.numel()
        )
    if conditioning_layout[1].index(final_dim) < len(conditioning_layout[0]):
        if conditioning_projection_weight.ndim != 2:
            raise ValueError("conditioning_projection_weight must be a matrix")
        conditioning_values, conditioning_layout, conditioning_offsets, _ = _unpack_nested_features(
            conditioning, conditioning_values, conditioning_layout, conditioning_projection_weight.shape[1]
        )
    input_ragged, input_packed_order = input_layout
    original_conditioning_ragged, original_conditioning_order = conditioning_layout
    sample_dim = element_rank - 3
    different_ragged_order = input_ragged != original_conditioning_ragged
    input_static = input_packed_order[len(input_ragged) :]
    ragged_sample = element_rank >= 3 and input_packed_order.index(sample_dim) < len(input_ragged)
    same_offsets = (
        ragged_sample
        and compiling
        and input_offsets is None
        and conditioning_offsets is None
        and input.packed_offsets() is conditioning.packed_offsets()
    )
    varying_sample_broadcast = (
        ragged_sample and not same_offsets and (compiling or is_external_fake(validation) or validation.item() != 1)
    )
    if different_ragged_order or varying_sample_broadcast:
        conditioning_values = _align_nested_conditioning(
            input,
            conditioning,
            input_values,
            conditioning_values,
            input_layout,
            conditioning_layout,
            input_offsets,
            conditioning_offsets,
        )
        conditioning_order = input_packed_order
        conditioning_ragged = input_ragged
    else:
        conditioning_order = original_conditioning_order
        conditioning_ragged = original_conditioning_ragged
    packed_sample_axis = element_rank >= 3 and not ragged_sample
    tail = (sample_dim, final_dim) if packed_sample_axis else (final_dim,)
    restore_order = None
    conditioning_static = conditioning_order[len(conditioning_ragged) :]
    if input_static[-len(tail) :] != tail or input_static != conditioning_static:
        axes = tuple(axis for axis in input_static if axis not in tail) + tail
        input_order = (0, *(input_static.index(axis) + 1 for axis in axes))
        conditioning_order = (0, *(conditioning_static.index(axis) + 1 for axis in axes))
        input_values = input_values.permute(input_order)
        conditioning_values = conditioning_values.permute(conditioning_order)
        restore_order = tuple(input_order.index(axis) for axis in range(input_values.ndim))
    if packed_sample_axis:
        input_values = input_values.unsqueeze(-2)
        conditioning_values = conditioning_values.unsqueeze(-2)
    elif is_compiling() or (
        is_external_fake(input_values)
        and any(isinstance(size, torch.SymInt) for size in (*input_values.shape[:-1], *conditioning_values.shape[:-1]))
    ):
        for input_size, conditioning_size in zip(input_values.shape[:-1], conditioning_values.shape[:-1], strict=True):
            torch._check(input_size == conditioning_size)
    elif input_values.shape[:-1] != conditioning_values.shape[:-1]:
        raise unsupported(
            "adaptive_layer_norm",
            "requires the broadcast sample axis to be static",
            ragged_dims=input_ragged,
            packed_dim_order=input_packed_order,
        )

    output = _adaptive_layer_norm_dense(
        input_values,
        conditioning_values,
        conditioning_projection_weight,
        conditioning_scale_bias,
        conditioning_norm_weight,
        input_norm_eps,
        conditioning_norm_eps,
    )
    if packed_sample_axis:
        output = output.squeeze(-2)
    if restore_order is not None:
        output = output.permute(restore_order)
    if packed_input_features:
        output = _restore_nested_features(output, original_input_values, restore_features)
    return input.packed_like(output)


@torch.library.custom_op(
    "oops::_validate_nested_adaptive_layer_norm_metadata",
    mutates_args=(),
    device_types="cpu",
)
def _validate_nested_adaptive_layer_norm_metadata(
    input_sizes: Tensor,
    conditioning_sizes: Tensor,
) -> Tensor:
    if input_sizes.shape[0] != conditioning_sizes.shape[0]:
        raise ValueError("adaptive_layer_norm nested input and conditioning batches must match")
    if input_sizes.shape[1] != conditioning_sizes.shape[1]:
        raise ValueError("adaptive_layer_norm nested input and conditioning elements must have the same rank")
    if torch.equal(input_sizes[:, :-1], conditioning_sizes[:, :-1]):
        return torch.ones((), dtype=torch.int64)

    element_rank = input_sizes.shape[1]
    sample_axis = element_rank - 3
    sample_compatible = element_rank >= 3 and (
        torch.equal(input_sizes[:, :sample_axis], conditioning_sizes[:, :sample_axis])
        and torch.equal(input_sizes[:, sample_axis + 1 : -1], conditioning_sizes[:, sample_axis + 1 : -1])
        and bool(
            torch.all(
                (conditioning_sizes[:, sample_axis] == 1)
                | (conditioning_sizes[:, sample_axis] == input_sizes[:, sample_axis])
            )
        )
    )
    if not sample_compatible:
        raise ValueError(
            "adaptive_layer_norm nested input and conditioning must match every leading element size per sample, "
            "except for unit conditioning at logical axis -3"
        )
    return input_sizes.new_full((), 2)


def _packed_layout(value: NestedTensor) -> tuple[tuple[int, ...], tuple[int, ...]]:
    ragged = value.ragged_dims
    order = value.packed_dim_order
    if torch.compiler.is_compiling():
        # Axis numbers describe storage order independently of dynamic lengths.
        for axis in (*ragged, *order):
            comptime.force_static(axis)
    return ragged, order


def _nested_feature_width(
    values: Tensor, sizes: Tensor, layout: tuple[tuple[int, ...], tuple[int, ...]], shared_width: int
) -> int:
    ragged, order = layout
    index = order.index(len(order) - 1)
    if index >= len(ragged):
        return values.shape[index - len(ragged) + 1]
    row_dims = (*ragged[:index], *ragged[index + 1 :])
    if not torch.compiler.is_compiling() and is_external_fake(values) and statically_known_true(shared_width == 0):
        torch._assert_async(_packed_feature_rows(sizes, list(row_dims), shared_width) >= 0)
    else:
        _feature_row_count(values, sizes, row_dims, shared_width)
    return shared_width


def _unpack_nested_features(
    value: NestedTensor,
    values: Tensor,
    layout: tuple[tuple[int, ...], tuple[int, ...]],
    width: int,
) -> tuple[Tensor, tuple[tuple[int, ...], tuple[int, ...]], Tensor, Tensor | None]:
    ragged, order = layout
    axis = len(order) - 1
    index = order.index(axis)
    row_dims = (*ragged[:index], *ragged[index + 1 :])
    fake_mode = (
        maybe_get_fake_mode(values)
        if not torch.compiler.is_compiling() and is_external_fake(values) and statically_known_true(width == 0)
        else None
    )
    if fake_mode is not None and fake_mode.shape_env is None:
        # Zero packed storage erases the row count. Standalone FakeTensor can use the retained shapes.
        _, shapes = value.concatenate()
        if any(shape[-1] != width for shape in shapes):
            raise ValueError("adaptive_layer_norm nested features must match the shared projection widths")
        row_count = sum(prod(shape[axis] for axis in row_dims) for shape in shapes)
    else:
        row_count = _feature_row_count(values, value.element_sizes(dtype=torch.int64), row_dims, width)
    device = values.device
    capture_safe = needs_capture_safe_copy(values)
    sizes = _device_metadata(value.element_sizes, device, capture_safe)
    counts = _packed_extents(sizes, row_dims)
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(dim=0)))
    aligned_layout = row_dims, (*order[:index], *order[index + 1 :], axis)
    shape = row_count, width, *values.shape[1:]
    if index == len(ragged) - 1 or statically_known_true(width == 0):
        return values.reshape(shape).movedim(1, -1), aligned_layout, offsets, None
    rows = torch.arange(row_count, device=values.device, dtype=torch.int64)
    batch, local = _packed_rows(rows, offsets, 1)
    suffix = _packed_extents(sizes, ragged[index + 1 :]).index_select(0, batch).clamp_min(1)
    starts = _device_metadata(value.packed_offsets, device, capture_safe).index_select(0, batch)
    channels = torch.arange(width, device=values.device, dtype=torch.int64)
    # Reinsert the channel coordinate at its original position among the packed axes.
    groups = local // suffix
    position = (groups[:, None] * width + channels) * suffix[:, None] + (starts + local % suffix)[:, None]
    indices = position.flatten()
    unpacked = values.index_select(0, indices).reshape(shape).movedim(1, -1)
    return unpacked, aligned_layout, offsets, indices


def _restore_nested_features(output: Tensor, original: Tensor, indices: Tensor | None) -> Tensor:
    shape = original.shape
    packed = output.movedim(-1, 1).reshape(shape)
    if indices is None:
        return packed
    return packed.new_empty(shape).index_copy(0, indices, packed)


def _align_nested_conditioning(
    input: NestedTensor,
    conditioning: NestedTensor,
    input_values: Tensor,
    conditioning_values: Tensor,
    input_layout: tuple[tuple[int, ...], tuple[int, ...]],
    conditioning_layout: tuple[tuple[int, ...], tuple[int, ...]],
    input_offsets: Tensor | None,
    conditioning_offsets: Tensor | None,
) -> Tensor:
    require_same_device("adaptive_layer_norm", input_values, conditioning_values)
    input_ragged, input_axes = input_layout
    conditioning_ragged, conditioning_axes = conditioning_layout
    input_static = input_axes[len(input_ragged) :]
    conditioning_static = conditioning_axes[len(conditioning_ragged) :]
    common_tail = tuple(axis for axis in input_static if any(axis == other for other in conditioning_static))
    additional_input = tuple(axis for axis in input_static if not any(axis == other for other in common_tail))
    additional_conditioning = tuple(
        axis for axis in conditioning_static if not any(axis == other for other in common_tail)
    )
    input_order = (*input_ragged, *additional_input)
    conditioning_order = (*conditioning_ragged, *additional_conditioning)
    input_tail_shape = tuple(input_values.shape[1 + input_static.index(axis)] for axis in additional_input)
    conditioning_permutation = (
        0,
        *(conditioning_static.index(axis) + 1 for axis in (*additional_conditioning, *common_tail)),
    )
    source = conditioning_values.permute(conditioning_permutation)
    aligned_static = (*additional_input, *common_tail)
    restore = (0, *(aligned_static.index(axis) + 1 for axis in input_static))

    device = input_values.device
    capture_safe = needs_capture_safe_copy(input_values)
    input_span = prod(input_tail_shape)
    rows = input_values.shape[0] * input_span
    defer_alignment = source.is_cuda and not statically_known_true(input_values.numel() > 0)
    live = torch.sym_min(1, input_values.numel()) if defer_alignment else 1
    row = torch.arange(rows * live, device=device, dtype=torch.int64)
    if input_offsets is None:
        input_offsets = _device_metadata(input.packed_offsets, device, capture_safe)
    batch, remaining = _packed_rows(row, input_offsets, input_span)
    input_sizes = _device_metadata(input.element_sizes, device, capture_safe)
    coordinates = {}
    for axis in reversed(input_order):
        width = input_sizes[:, axis].index_select(0, batch).clamp_min(1)
        coordinates[axis] = remaining % width
        remaining = remaining // width

    conditioning_sizes = _device_metadata(conditioning.element_sizes, device, capture_safe)
    local = torch.zeros_like(batch)
    for axis in conditioning_order:
        width = conditioning_sizes[:, axis].index_select(0, batch)
        coordinate = torch.where(width == 1, 0, coordinates[axis])
        local = local * width + coordinate
    packed_rank = 1 + len(additional_conditioning)
    conditioning_span = prod(source.shape[1:packed_rank])
    if conditioning_offsets is None:
        conditioning_offsets = _device_metadata(conditioning.packed_offsets, device, capture_safe)
    conditioning_offset = conditioning_offsets.index_select(0, batch)
    index = conditioning_offset * conditioning_span + local
    shape = (input_values.shape[0], *input_tail_shape, *source.shape[packed_rank:])
    if defer_alignment:
        # Deferred empty execution skips both the source flattening copy and its scatter adjoint.
        return _align_conditioning_rows(source, index, packed_rank, list(shape), list(restore), live)
    aligned = source.flatten(0, packed_rank - 1).index_select(0, index)
    return aligned.reshape(shape).permute(restore)


@torch.library.register_fake(_validate_nested_adaptive_layer_norm_metadata)
def _validate_nested_adaptive_layer_norm_metadata_fake(
    input_sizes: Tensor,
    conditioning_sizes: Tensor,
) -> Tensor:
    del conditioning_sizes
    return torch.empty((), device=input_sizes.device, dtype=torch.int64)


@torch.library.custom_op(
    "oops::_adaptive_layer_norm_packed_feature_rows",
    mutates_args=(),
    device_types="cpu",
)
def _packed_feature_rows(sizes: Tensor, ragged: list[int], width: int) -> Tensor:
    if not bool(torch.all(sizes[:, -1] == width)):
        raise ValueError("adaptive_layer_norm nested features must match the shared projection widths")
    return _packed_extents(sizes, ragged).sum()


def _packed_extents(sizes: Tensor, axes: tuple[int, ...] | list[int]) -> Tensor:
    lengths = sizes.new_ones(sizes.shape[0])
    for axis in axes:
        lengths = lengths * sizes[:, axis]
    return lengths


@torch.library.register_fake(_packed_feature_rows)
def _packed_feature_rows_fake(sizes: Tensor, ragged: list[int], width: int) -> Tensor:
    del ragged, width
    return sizes.new_empty(())


def _packed_rows(rows: Tensor, offsets: Tensor, span: int) -> tuple[Tensor, Tensor]:
    batch = torch.bucketize(rows // torch.sym_max(span, 1), offsets[1:], right=True)
    return batch, rows - offsets.index_select(0, batch) * span


def _device_metadata(read: Callable[..., Tensor], device: torch.device, capture_safe: bool) -> Tensor:
    metadata = read(device=None if capture_safe else device, dtype=torch.int64)
    return copy_cpu_geometry_to_cuda(metadata, device) if capture_safe else metadata


def _feature_row_count(values: Tensor, sizes: Tensor, row_dims: tuple[int, ...], width: int) -> int:
    packed_rows = _packed_feature_rows(sizes, list(row_dims), width)
    if not torch.compiler.is_compiling() and is_external_fake(packed_rows) and statically_known_true(width > 0):
        known_rows = values.shape[0] // width
        torch._assert_async(packed_rows == known_rows)
        return known_rows
    row_count = packed_rows.item()
    torch._check(row_count >= 0)
    if statically_known_true(width > 0):
        known_rows = values.shape[0] // width
        torch._check(row_count == known_rows)
        return known_rows
    return row_count


def _alignment_fake_tensor(reference, shape, live):
    strides = reference.new_empty(shape).stride()
    return torch.empty_strided(
        shape, tuple(live * stride for stride in strides), device=reference.device, dtype=reference.dtype
    )


@torch.library.custom_op("oops::_adaptive_layer_norm_align_conditioning", mutates_args=(), device_types="cuda")
def _align_conditioning_rows(
    source: Tensor, index: Tensor, packed_rank: int, shape: list[int], order: list[int], live: int
) -> Tensor:
    if not live:
        aligned = source.new_zeros(()).as_strided(shape, (0,) * len(shape))
    else:
        aligned = source.flatten(0, packed_rank - 1).index_select(0, index).reshape(shape)
    return aligned.permute(order)


@_align_conditioning_rows.register_fake
def _align_conditioning_rows_fake(source, index, packed_rank, shape, order, live):
    return _alignment_fake_tensor(source, shape, live).permute(order)


@torch.library.custom_op("oops::_adaptive_layer_norm_align_conditioning_backward", mutates_args=(), device_types="cuda")
def _align_conditioning_adjoint(
    grad: Tensor, index: Tensor, source_shape: list[int], packed_rank: int, inverse: list[int], live: int
) -> Tensor:
    if not live:
        return grad.new_zeros((1,) * len(source_shape))
    flat_shape = (prod(source_shape[:packed_rank]), *source_shape[packed_rank:])
    grad = grad.permute(inverse).reshape(index.shape[0], *flat_shape[1:])
    return torch.ops.aten.index_select_backward(grad, flat_shape, 0, index).reshape(source_shape)


@_align_conditioning_adjoint.register_fake
def _align_conditioning_adjoint_fake(grad, index, source_shape, packed_rank, inverse, live):
    return grad.new_empty(compact_shape(tuple(source_shape), live))


def _setup_align_conditioning(ctx, inputs, output):
    source, index, ctx.packed_rank, _, order, ctx.live = inputs
    ctx.source_shape = list(source.shape)
    ctx.inverse = [order.index(axis) for axis in range(len(order))]
    ctx.save_for_backward(index)


def _backward_align_conditioning(ctx, grad):
    (index,) = ctx.saved_tensors
    backing = _align_conditioning_adjoint(grad, index, ctx.source_shape, ctx.packed_rank, ctx.inverse, ctx.live)
    gradient = restore_compact_view(backing, tuple(ctx.source_shape), ctx.live)
    return gradient, None, None, None, None, None


_align_conditioning_rows.register_autograd(_backward_align_conditioning, setup_context=_setup_align_conditioning)
