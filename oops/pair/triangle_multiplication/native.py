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

_OPERATOR = "triangle_multiplication"


def _canonical_square_cell_offsets(
    operator: str,
    operand: str,
    row_offsets: Tensor,
    inner_offsets: Tensor | None,
    packed_rank: int,
    static_width: int,
    total_positions: int,
) -> Tensor:
    _validate_cpu_offsets(operator, operand, "row", row_offsets)
    row_sizes = row_offsets[1:] - row_offsets[:-1]

    if packed_rank == 2:
        if inner_offsets is not None:
            raise ValueError(f"{operator} {operand} has inconsistent packed rank metadata")
        if not torch.equal(row_sizes, torch.full_like(row_sizes, static_width)):
            raise ValueError(f"{operator} {operand} token dims must be square (N, N) per sample")
        cell_offsets = row_offsets * static_width
    elif packed_rank == 1:
        if inner_offsets is None:
            raise ValueError(f"{operator} {operand} inner offsets are required for flattened pair storage")
        _validate_cpu_offsets(operator, operand, "inner", inner_offsets)
        if inner_offsets.numel() != int(row_offsets[-1]) + 1:
            raise ValueError(f"{operator} {operand} inner offsets do not cover every packed row")
        row_widths = inner_offsets[1:] - inner_offsets[:-1]
        sample_indices = torch.repeat_interleave(
            torch.arange(row_sizes.numel(), dtype=torch.int64),
            row_sizes,
        )
        expected_widths = row_sizes.index_select(0, sample_indices)
        if not torch.equal(row_widths, expected_widths):
            raise ValueError(f"{operator} {operand} token dims must be square (N, N) per sample")
        cell_offsets = inner_offsets.index_select(0, row_offsets)
    else:
        raise ValueError(f"{operator} {operand} packed layout must retain one or two pair axes; got rank {packed_rank}")

    if int(cell_offsets[-1]) != total_positions:
        raise ValueError(
            f"{operator} {operand} packed layout covers {int(cell_offsets[-1])} positions, "
            f"but packed values contain {total_positions}"
        )
    return cell_offsets.contiguous()


def _validate_cpu_offsets(operator: str, operand: str, level: str, offsets: Tensor) -> None:
    if offsets.device.type != "cpu" or offsets.dtype is not torch.int64 or offsets.dim() != 1:
        raise ValueError(f"{operator} {operand} {level} offsets must be a one-dimensional CPU int64 tensor")
    if offsets.numel() == 0 or int(offsets[0]) != 0 or bool(torch.any(offsets[1:] < offsets[:-1])):
        raise ValueError(f"{operator} {operand} {level} offsets must be monotonic and start at zero")


_NESTED_TRIANGLE_METADATA_SCHEMA = (
    "(Tensor pair_sizes, SymInt pair_channels, Tensor pair_row_offsets, Tensor? pair_inner_offsets, "
    "int pair_packed_rank, "
    "SymInt pair_static_width, SymInt pair_total_positions, Tensor? mask_sizes, Tensor? mask_row_offsets, "
    "Tensor? mask_inner_offsets, int mask_packed_rank, SymInt mask_static_width, "
    "SymInt mask_total_positions) -> Tensor"
)


@torch.library.custom_op(
    "oops::_canonicalize_nested_triangle_metadata",
    mutates_args=(),
    device_types="cpu",
    schema=_NESTED_TRIANGLE_METADATA_SCHEMA,
)
def _canonicalize_nested_triangle_metadata(
    pair_sizes: Tensor,
    pair_channels: int,
    pair_row_offsets: Tensor,
    pair_inner_offsets: Tensor | None,
    pair_packed_rank: int,
    pair_static_width: int,
    pair_total_positions: int,
    mask_sizes: Tensor | None,
    mask_row_offsets: Tensor | None,
    mask_inner_offsets: Tensor | None,
    mask_packed_rank: int,
    mask_static_width: int,
    mask_total_positions: int,
) -> Tensor:
    if not torch.equal(pair_sizes[:, -3], pair_sizes[:, -2]):
        raise ValueError("triangle_multiplication nested pair token dims must be square (N, N) per sample")
    if bool(torch.any(pair_sizes[:, -1] != pair_channels)):
        raise ValueError("triangle_multiplication nested pair channels must match packed values")
    pair_cells = _canonical_square_cell_offsets(
        _OPERATOR,
        "pair",
        pair_row_offsets,
        pair_inner_offsets,
        pair_packed_rank,
        pair_static_width,
        pair_total_positions,
    )
    if mask_row_offsets is None:
        if mask_inner_offsets is not None or mask_packed_rank != 0 or mask_total_positions != 0:
            raise ValueError("triangle_multiplication pair_mask metadata is incomplete")
        return pair_row_offsets.clone()

    if mask_sizes is None or not torch.equal(pair_sizes[:, -3:-1], mask_sizes[:, -2:]):
        raise ValueError("triangle_multiplication pair_mask token dims must match the pair per sample")
    mask_cells = _canonical_square_cell_offsets(
        _OPERATOR,
        "pair_mask",
        mask_row_offsets,
        mask_inner_offsets,
        mask_packed_rank,
        mask_static_width,
        mask_total_positions,
    )
    if not torch.equal(pair_row_offsets, mask_row_offsets) or not torch.equal(pair_cells, mask_cells):
        raise ValueError("triangle_multiplication pair_mask layout must match the pair layout per sample")
    return pair_row_offsets.clone()


@torch.library.register_fake(_canonicalize_nested_triangle_metadata)
def _canonicalize_nested_triangle_metadata_fake(
    pair_sizes: Tensor,
    pair_channels: int,
    pair_row_offsets: Tensor,
    pair_inner_offsets: Tensor | None,
    pair_packed_rank: int,
    pair_static_width: int,
    pair_total_positions: int,
    mask_sizes: Tensor | None,
    mask_row_offsets: Tensor | None,
    mask_inner_offsets: Tensor | None,
    mask_packed_rank: int,
    mask_static_width: int,
    mask_total_positions: int,
) -> Tensor:
    del pair_sizes, pair_channels, pair_inner_offsets, pair_packed_rank, pair_static_width, pair_total_positions
    del mask_sizes, mask_row_offsets, mask_inner_offsets, mask_packed_rank, mask_static_width, mask_total_positions
    return torch.empty_like(pair_row_offsets, dtype=torch.int64)
