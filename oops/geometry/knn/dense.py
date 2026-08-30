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
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    INT32_MAX,
    STANDARD_FLOAT_DTYPES,
    needs_grad,
    require_no_forward_mode,
    require_same_device,
    require_shape,
    require_strided,
    resolve_neg_for_layout,
    unsupported,
    zeros_with_dependency,
)

from .triton import segmented_masked_knn, supports_segmented_masked_knn

_SUPPORTED_MASK_DTYPES = (
    torch.bool,
    torch.uint8,
    torch.uint16,
    torch.uint32,
    torch.uint64,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    *STANDARD_FLOAT_DTYPES,
    torch.float64,
)


def _masked_knn_dense(
    coordinates: Tensor,
    mask: Tensor,
    num_neighbors: int,
    eps: float,
) -> tuple[Tensor, Tensor, Tensor]:
    require_no_forward_mode("masked_knn", coordinates, mask)
    require_same_device("masked_knn", coordinates, mask)
    if mask.is_complex():
        raise ValueError("masked_knn mask must be non-complex")
    if coordinates.ndim not in (2, 3) or mask.ndim != coordinates.ndim - 1:
        raise ValueError("masked_knn dense coordinates and mask must have shapes (N, 3)/(N,) or (B, N, 3)/(B, N)")
    require_strided("masked_knn", coordinates, mask)
    require_shape(coordinates.shape[-1] == 3, "masked_knn coordinates must have width 3")
    for axis in range(mask.ndim):
        require_shape(
            coordinates.shape[axis] == mask.shape[axis],
            "masked_knn coordinates and mask must have matching sample dimensions",
        )
    _validate_operands(coordinates, mask)
    unbatched = coordinates.ndim == 2
    out_prefix = (coordinates.shape[0],) if unbatched else (coordinates.shape[0], coordinates.shape[1])
    batches = 1 if unbatched else coordinates.shape[0]
    points = coordinates.shape[0] if unbatched else coordinates.shape[1]
    total_points = batches * points
    if num_neighbors == 0 or statically_known_true(total_points == 0):
        return _empty_result(coordinates, (*out_prefix, num_neighbors))

    device = coordinates.device
    coordinate_values = resolve_neg_for_layout(coordinates).reshape(total_points, 3).contiguous()
    mask_values = resolve_neg_for_layout(mask).reshape(total_points).contiguous()
    offsets = torch.arange(batches + 1, dtype=torch.int64, device=device) * points
    batch_dtype = torch.int32 if statically_known_true(batches <= INT32_MAX) else torch.int64
    batch_indices = (
        torch.arange(batches, dtype=batch_dtype, device=device)
        .unsqueeze(1)
        .expand(batches, points)
        .reshape(total_points)
        .contiguous()
    )
    distances, local_indices, valid = _run_segmented(
        coordinate_values,
        mask_values,
        offsets,
        batch_indices,
        num_neighbors,
        eps,
        source=(coordinates, mask),
    )
    out_shape = (*out_prefix, num_neighbors)
    return distances.reshape(out_shape), local_indices.reshape(out_shape), valid.reshape(out_shape)


def _validate_operands(coordinates: Tensor, mask: Tensor) -> None:
    if (
        not coordinates.is_cuda
        or coordinates.dtype not in STANDARD_FLOAT_DTYPES
        or mask.dtype not in _SUPPORTED_MASK_DTYPES
    ):
        raise unsupported(
            "masked_knn",
            "requires CUDA float16/bfloat16/float32 coordinates and a supported truthy mask",
            coordinate_dtype=coordinates.dtype,
            mask_dtype=mask.dtype,
            device=coordinates.device,
        )


def _empty_result(coordinates: Tensor, shape: tuple[int, ...]) -> tuple[Tensor, Tensor, Tensor]:
    device = coordinates.device
    if needs_grad(coordinates):
        # A quadratic zero keeps the first VJP differentiable even for a constant seed.
        distances = zeros_with_dependency(coordinates, shape).square()
    else:
        distances = torch.empty(shape, dtype=coordinates.dtype, device=device)
    indices = torch.empty(shape, dtype=torch.int64, device=device)
    valid = torch.empty(shape, dtype=torch.bool, device=device)
    return distances, indices, valid


def _run_segmented(
    coordinate_values: Tensor,
    mask_values: Tensor,
    offsets: Tensor,
    batch_indices: Tensor,
    num_neighbors: int,
    eps: float,
    *,
    source: tuple[Tensor, Tensor] | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    if not supports_segmented_masked_knn(
        coordinate_values,
        mask_values,
        offsets,
        batch_indices,
        num_neighbors,
    ):
        coordinates, mask = source if source is not None else (coordinate_values, mask_values)
        raise unsupported(
            "masked_knn",
            "requires canonical packed CUDA float16/bfloat16/float32 coordinates, a matching truthy mask, "
            "and launchable segmented metadata",
            coordinate_shape=tuple(coordinates.shape),
            coordinate_dtype=coordinates.dtype,
            mask_shape=tuple(mask.shape),
            mask_dtype=mask.dtype,
            device=coordinate_values.device,
            num_neighbors=num_neighbors,
        )
    return segmented_masked_knn(
        coordinate_values,
        mask_values,
        offsets,
        batch_indices,
        num_neighbors,
        eps,
    )
