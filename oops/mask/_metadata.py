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

from oops.runtime import require_strided, unsupported

MASK_DTYPES = (
    torch.bool,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
    torch.uint16,
    torch.uint32,
    torch.uint64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
)


def _prepare_cuda_mask_operand(values: Tensor, operator: str) -> Tensor:
    require_strided(operator, values)
    if values.is_complex():
        return values.bool()
    if values.dtype not in MASK_DTYPES:
        raise unsupported(operator, "requires floating, complex, integer, or boolean mask values", dtype=values.dtype)
    return values


def _packed_msa_layout(msa_mask: NestedTensor, operator: str) -> tuple[Tensor, Tensor, Tensor, bool]:
    if msa_mask.dim() != 3:
        raise ValueError(f"{operator} nested elements must have shape (M_i, N_i)")
    values = msa_mask.values()
    if not values.is_cuda:
        raise unsupported(operator, "requires CUDA packed values", device=values.device)
    values = _prepare_cuda_mask_operand(values, operator)
    return (
        values,
        msa_mask.element_sizes(dtype=torch.int64),
        msa_mask.packed_offsets(dtype=torch.int64),
        msa_mask.packed_dim_order == (1, 0),
    )


def _validate_token_offsets(offsets: Tensor, total: int) -> list[int]:
    if offsets.device.type != "cpu" or offsets.dtype is not torch.int64 or offsets.dim() != 1:
        raise ValueError("pair_mask_from_token_mask offsets must be one-dimensional CPU int64")
    if offsets.numel() == 0:
        raise ValueError("pair_mask_from_token_mask offsets must include the initial zero")
    boundaries = offsets.tolist()
    if boundaries[0] != 0 or any(right < left for left, right in zip(boundaries, boundaries[1:])):
        raise ValueError("pair_mask_from_token_mask offsets must be monotonic and start at zero")
    if boundaries[-1] != total:
        raise ValueError("pair_mask_from_token_mask offsets do not cover packed token values")
    return boundaries


def _validate_msa_layout(
    element_sizes: Tensor, input_offsets: Tensor, input_total: int, static_volume: int = 1
) -> tuple[list[list[int]], list[int]]:
    if (
        element_sizes.device.type != "cpu"
        or element_sizes.dtype is not torch.int64
        or element_sizes.dim() != 2
        or element_sizes.shape[1] != 2
    ):
        raise ValueError("token_mask_from_msa_mask element_sizes must be (batch, 2) CPU int64")
    samples = element_sizes.shape[0]
    sizes = element_sizes.tolist()
    if any(rows < 0 or columns < 0 for rows, columns in sizes):
        raise ValueError("token_mask_from_msa_mask element sizes must be non-negative")
    if input_offsets.device.type != "cpu" or input_offsets.dtype is not torch.int64:
        raise ValueError("token_mask_from_msa_mask offsets must be CPU int64")
    if input_offsets.dim() != 1 or input_offsets.shape[0] != samples + 1:
        raise ValueError("token_mask_from_msa_mask offsets must contain one boundary per sample")
    offsets = input_offsets.tolist()
    if offsets[0] != 0 or any(right < left for left, right in zip(offsets, offsets[1:])):
        raise ValueError("token_mask_from_msa_mask offsets must be monotonic and start at zero")
    if any(rows * columns > (1 << 63) - 1 for rows, columns in sizes):
        raise ValueError("token_mask_from_msa_mask element area overflows int64 packed storage")
    if offsets[-1] != input_total or any(
        (right - left) * static_volume != rows * columns
        for (rows, columns), left, right in zip(sizes, offsets, offsets[1:])
    ):
        raise ValueError("token_mask_from_msa_mask offsets do not match rectangular element sizes")
    return sizes, offsets
