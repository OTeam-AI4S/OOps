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
from torch._dynamo.comptime import comptime
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    INT32_MAX,
    is_compiling,
    is_external_fake,
    is_tracing,
    plain_tensor_call,
    require_no_forward_mode,
    require_same_device,
    require_shape,
    require_strided,
    resolve_neg_for_layout,
)
from oops.runtime.capture import copy_cpu_geometry_to_cuda, needs_capture_safe_copy
from oops.runtime.nested import rectangular_values
from oops.runtime.validation import validate_cpu_packed_offsets

from .dense import _empty_result, _run_segmented, _validate_operands


def _masked_knn_nested(
    coordinates: NestedTensor,
    mask: NestedTensor,
    num_neighbors: int,
    eps: float,
) -> tuple[NestedTensor, NestedTensor, NestedTensor]:
    coordinate_values, mask_values, coordinate_cpu_offsets, mask_cpu_offsets, widths, total_points = (
        _nested_masked_knn_inputs(coordinates, mask, prepare_values=num_neighbors > 0)
    )
    require_no_forward_mode("masked_knn", coordinate_values, mask_values)
    require_same_device("masked_knn", coordinate_values, mask_values)

    validation = _check_nested_masked_knn_metadata(
        coordinate_cpu_offsets,
        mask_cpu_offsets,
        total_points,
        mask_values.numel(),
        widths,
    )
    if validation is not None:
        if is_compiling() or not is_external_fake(validation):
            torch._check_tensor_all(validation)
        else:
            torch._assert_async(validation)

    _validate_operands(coordinate_values, mask_values)
    if num_neighbors == 0:
        distances, indices, valid = _empty_result(coordinate_values, (total_points, 0))
        return _wrap_nested_masked_knn_result(coordinates, coordinate_cpu_offsets, distances, indices, valid)

    coordinate_values, offsets, batch_indices = _nested_masked_knn_metadata(
        coordinates, coordinate_values, coordinate_cpu_offsets
    )
    distances, local_indices, valid = _run_segmented(
        coordinate_values,
        mask_values,
        offsets,
        batch_indices,
        num_neighbors,
        eps,
    )
    return _wrap_nested_masked_knn_result(coordinates, coordinate_cpu_offsets, distances, local_indices, valid)


def _nested_masked_knn_inputs(
    coordinates: NestedTensor, mask: NestedTensor, *, prepare_values: bool
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None, int]:
    if coordinates.ndim != 3 or mask.ndim != 2:
        raise ValueError("masked_knn coordinates and mask must have (N_i, 3) and (N_i,) elements")
    mask_values = mask.values()
    if mask_values.is_complex():
        raise ValueError("masked_knn mask must be non-complex")
    ragged = coordinates.ragged_dims
    if is_compiling():
        for axis in ragged:
            comptime.force_static(axis)
    coordinate_values = coordinates.values() if ragged else rectangular_values(coordinates)
    require_strided("masked_knn", coordinate_values, mask_values)
    if prepare_values and coordinate_values.is_cuda and is_tracing(coordinate_values):
        coordinate_values = resolve_neg_for_layout(coordinate_values)
    coordinate_offsets = coordinates.packed_offsets(dtype=torch.int64)
    mask_offsets = mask.packed_offsets(dtype=torch.int64)
    widths = None
    if not ragged:
        require_shape(coordinate_values.shape[2] == 3, "masked_knn coordinates must have width 3")
        coordinate_offsets = coordinate_offsets * coordinate_values.shape[1]
        total_points = coordinate_values.shape[0] * coordinate_values.shape[1]
        if prepare_values:
            coordinate_values = coordinate_values.flatten(0, 1)
    elif ragged == (0,):
        require_shape(coordinate_values.shape[1] == 3, "masked_knn coordinates must have width 3")
        total_points = coordinate_values.shape[0]
    else:
        widths = coordinates.element_sizes()[:, 1]
        coordinate_offsets = coordinate_offsets // 3
        if ragged == (1,):
            batches, points = coordinates.shape[:2] if coordinates.batch_first else coordinates.shape[:2][::-1]
            require_shape(
                coordinate_values.shape[0] == 3 * batches, "masked_knn packed coordinates must cover each sample"
            )
            require_shape(coordinate_values.shape[1] == points, "masked_knn packed coordinates must cover every point")
            coordinate_offsets = coordinate_offsets * points
            total_points = batches * points
            if prepare_values:
                coordinate_values = coordinate_values.unflatten(0, (batches, 3))
                coordinate_values = coordinate_values.transpose(1, 2).flatten(0, 1)
        else:
            require_shape(coordinate_values.numel() % 3 == 0, "masked_knn coordinates must have width 3")
            total_points = coordinate_values.numel() // 3
            if prepare_values:
                coordinate_values = coordinate_values.reshape(-1, 3)
    if not mask.ragged_dims:
        mask_offsets = mask_offsets * mask_values.shape[1]
        if prepare_values:
            mask_values = mask_values.flatten()
    if prepare_values:
        coordinate_values, mask_values = coordinate_values.contiguous(), mask_values.contiguous()
    return coordinate_values, mask_values, coordinate_offsets, mask_offsets, widths, total_points


def _nested_masked_knn_metadata(
    coordinates: NestedTensor, values: Tensor, cpu_offsets: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    device = values.device
    ragged = coordinates.ragged_dims
    if is_compiling():
        for axis in ragged:
            comptime.force_static(axis)
    # The largest sample identifier is the number of boundaries minus two.
    batch_dtype = torch.int32 if statically_known_true(cpu_offsets.shape[0] <= INT32_MAX + 2) else torch.int64
    if needs_capture_safe_copy(values):
        offsets = copy_cpu_geometry_to_cuda(cpu_offsets, device)
    else:
        offsets = coordinates.packed_offsets(device=device, dtype=torch.int64)
        if ragged == (0,):
            batch_indices = coordinates.packed_batch_indices(device=device, dtype=batch_dtype)
            return values, offsets, batch_indices
        if ragged:
            offsets = offsets // 3
        if len(ragged) < 2:
            points = coordinates.shape[1 if coordinates.batch_first else 0]
            offsets = offsets * points
    lengths = offsets[1:] - offsets[:-1]
    total = values.shape[0]
    batch_indices = torch.repeat_interleave(
        torch.arange(lengths.shape[0], dtype=batch_dtype, device=device), lengths, output_size=total
    )
    if ragged == (1, 0):
        first = offsets.index_select(0, batch_indices)
        width = lengths.index_select(0, batch_indices)
        point = torch.arange(total, device=device) + 2 * first
        feature = torch.arange(3, device=device)
        source = point[:, None] + width[:, None] * feature
        values = values.flatten().index_select(0, source.flatten()).view(total, 3)
    return values, offsets, batch_indices


def _wrap_nested_masked_knn_result(
    coordinates: NestedTensor, offsets: Tensor, distances: Tensor, indices: Tensor, valid: Tensor
) -> tuple[NestedTensor, NestedTensor, NestedTensor]:
    ragged = coordinates.ragged_dims
    if is_compiling():
        for axis in ragged:
            comptime.force_static(axis)
    batches, points = coordinates.shape[:2] if coordinates.batch_first else coordinates.shape[:2][::-1]
    width = distances.shape[1]
    sizes = coordinates.element_sizes(dtype=torch.int64)
    sizes = torch.cat((sizes[:, :1], sizes.new_full((batches, 1), width)), dim=1)
    output_ragged = (0,) if len(ragged) == 2 or ragged == (0,) else ()
    if not output_ragged:
        require_shape(distances.shape[0] == batches * points, "masked_knn output must cover every point")
        offsets = torch.arange(batches + 1, dtype=torch.int64, device=offsets.device)
        distances = distances.unflatten(0, (batches, points))
        indices = indices.unflatten(0, (batches, points))
        valid = valid.unflatten(0, (batches, points))

    def wrap(values: Tensor) -> NestedTensor:
        return NestedTensor.from_packed(
            values,
            offsets,
            sizes,
            permutation=(0, 1),
            ragged_dims=output_ragged,
            batch_first=coordinates.batch_first,
            padding_value=coordinates.padding_value,
            mask_value=coordinates.mask_value,
            outer_size=(*coordinates.shape[:2], width),
            validate=False,
            materialize_python_metadata=False,
            mark_dynamic=False,
        )

    return wrap(distances), wrap(indices), wrap(valid)


_SCHEMA = (
    "(Tensor coordinate_offsets, Tensor mask_offsets, SymInt coordinate_total, "
    "SymInt mask_total, Tensor? coordinate_widths) -> Tensor"
)


def _check_nested_masked_knn_metadata(
    coordinate_offsets: Tensor,
    mask_offsets: Tensor,
    coordinate_total: int,
    mask_total: int,
    coordinate_widths: Tensor | None,
) -> Tensor | None:
    offsets = (coordinate_offsets, mask_offsets)
    if plain_tensor_call(*offsets) and all(
        type(value) is Tensor and value.device.type == "cpu" and value.layout is torch.strided for value in offsets
    ):
        _validate_metadata(coordinate_offsets, mask_offsets, coordinate_total, mask_total, coordinate_widths)
        return None
    return _validate_nested_masked_knn_metadata(
        coordinate_offsets, mask_offsets, coordinate_total, mask_total, coordinate_widths
    )


def _validate_metadata(
    coordinate_offsets: Tensor,
    mask_offsets: Tensor,
    coordinate_total: int,
    mask_total: int,
    coordinate_widths: Tensor | None,
) -> None:
    if coordinate_widths is not None and not bool((coordinate_widths == 3).all()):
        raise ValueError("masked_knn coordinates must have width 3")
    validate_cpu_packed_offsets(
        "masked_knn",
        coordinate_offsets,
        coordinate_total,
        operand="coordinates",
        total_mismatch_message="masked_knn coordinates offsets do not cover their packed values",
    )
    if (
        coordinate_total == mask_total
        and mask_offsets.device.type == "cpu"
        and mask_offsets.dtype is torch.int64
        and torch.equal(coordinate_offsets, mask_offsets)
    ):
        return
    validate_cpu_packed_offsets(
        "masked_knn",
        mask_offsets,
        mask_total,
        operand="mask",
        total_mismatch_message="masked_knn mask offsets do not cover their packed values",
    )
    raise ValueError("masked_knn coordinates and mask must have matching per-sample lengths")


@torch.library.custom_op(
    "oops::_validate_nested_masked_knn_metadata",
    mutates_args=(),
    device_types="cpu",
    schema=_SCHEMA,
)
def _validate_nested_masked_knn_metadata(
    coordinate_offsets: Tensor,
    mask_offsets: Tensor,
    coordinate_total: int,
    mask_total: int,
    coordinate_widths: Tensor | None,
) -> Tensor:
    _validate_metadata(coordinate_offsets, mask_offsets, coordinate_total, mask_total, coordinate_widths)
    return torch.ones((), dtype=torch.bool, device=coordinate_offsets.device)


@torch.library.register_fake(_validate_nested_masked_knn_metadata)
def _validate_nested_masked_knn_metadata_fake(
    coordinate_offsets: Tensor,
    mask_offsets: Tensor,
    coordinate_total: int,
    mask_total: int,
    coordinate_widths: Tensor | None,
) -> Tensor:
    del mask_offsets, coordinate_total, mask_total, coordinate_widths
    return torch.empty((), dtype=torch.bool, device=coordinate_offsets.device)
