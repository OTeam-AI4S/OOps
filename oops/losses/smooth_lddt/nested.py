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

from oops.runtime import (
    STANDARD_FLOAT_DTYPES,
    require_broadcast_axes,
    require_cuda,
    require_no_forward_mode,
    require_same_device,
    require_shape,
    require_shape_match,
    require_strided,
    unsupported,
)
from oops.runtime.nested import packed_tail_values

from .triton.packed import _triton_smooth_lddt_loss_packed

_OPERATOR = "smooth_lddt_loss"
_METADATA_DTYPES = (torch.bool, *STANDARD_FLOAT_DTYPES)


def _coordinate_values(operand: NestedTensor) -> Tensor:
    if operand.ndim != 4 or operand.ragged_dims != (1,):
        raise unsupported(_OPERATOR, "nested coordinates require (S, A_i, 3) elements with ragged atom axes")
    values, _ = packed_tail_values(operand, (0, 2))
    require_shape(values.shape[2] == 3, "coordinates must have a final width of 3")
    return values


def _metadata_values(operand: NestedTensor) -> Tensor:
    if operand.ndim == 2 and operand.ragged_dims == (0,):
        return operand.values()
    if operand.ndim == 3 and operand.ragged_dims == (1,):
        return operand.values()
    raise unsupported(_OPERATOR, "nested metadata require (A_i,) or (S, A_i) elements with ragged atom axes")


def _smooth_lddt_loss_nested(
    predicted_coordinates: Tensor,
    true_coordinates: Tensor,
    is_nucleotide: Tensor,
    coordinates_mask: Tensor,
    *,
    nucleic_acid_cutoff: float,
    other_cutoff: float,
    multiplicity: int,
    per_sample: bool,
    return_pair_weights: bool,
    return_pair_counts: bool,
) -> Tensor | tuple[Tensor, Tensor]:
    if not (
        isinstance(predicted_coordinates, NestedTensor)
        and isinstance(true_coordinates, NestedTensor)
        and isinstance(is_nucleotide, NestedTensor)
        and isinstance(coordinates_mask, NestedTensor)
    ):
        raise ValueError(f"{_OPERATOR} requires all operands to be nested when using nested coordinates")

    predicted = _coordinate_values(predicted_coordinates)
    true = _coordinate_values(true_coordinates)
    nucleotide = _metadata_values(is_nucleotide)
    mask = _metadata_values(coordinates_mask)
    require_same_device(_OPERATOR, predicted, true, nucleotide, mask)
    require_cuda(_OPERATOR, predicted, true, nucleotide, mask)
    require_strided(_OPERATOR, predicted, true, nucleotide, mask)
    require_no_forward_mode(_OPERATOR, predicted, true, mask)
    if (
        predicted.dtype not in STANDARD_FLOAT_DTYPES
        or true.dtype not in STANDARD_FLOAT_DTYPES
        or nucleotide.dtype not in _METADATA_DTYPES
        or mask.dtype not in _METADATA_DTYPES
    ):
        raise unsupported(_OPERATOR, "requires float16/bfloat16/float32 coordinates and bool or floating metadata")

    if return_pair_counts and mask.dtype is not torch.bool:
        raise ValueError("return_pair_counts requires a boolean coordinates_mask")

    atoms, samples = predicted.shape[:2]
    if multiplicity != 1:
        require_shape(multiplicity == samples, "nested multiplicity must equal the sample axis when specified")
    offsets = predicted_coordinates.packed_offsets(dtype=torch.int64)
    other_offsets = []
    for values, nested in ((true, true_coordinates), (nucleotide, is_nucleotide), (mask, coordinates_mask)):
        require_shape(values.shape[0] == atoms, "nested operands must have the same packed atom count")
        sample_axis = values.shape[1] if values.ndim > 1 else 1
        require_broadcast_axes((sample_axis,), (samples,), "nested sample axes must be shared or match predictions")
        operand_offsets = nested.packed_offsets(dtype=torch.int64)
        require_shape_match(operand_offsets.shape, offsets.shape, "nested operands must have the same batch size")
        other_offsets.append(operand_offsets)

    return _triton_smooth_lddt_loss_packed(
        predicted,
        true,
        nucleotide,
        mask,
        offsets,
        other_offsets,
        nucleic_acid_cutoff,
        other_cutoff,
        per_sample=per_sample,
        return_pair_weights=return_pair_weights,
        return_pair_counts=return_pair_counts,
    )
