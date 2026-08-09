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
import triton
import triton.language as tl
from torch import Tensor

from oops.core._math import _ceil_div
from oops.runtime.cuda import launch_program_tiles

from .kernel import _logical_program, _rows_dot_weight
from .schedule import GemmTile


def _launch_project_normalized_gradient(
    upstream: Tensor,
    output_weight: Tensor,
    tile: GemmTile,
    precision: str,
    *,
    fp16_accumulation: bool = False,
    out_dtype: torch.dtype = torch.float32,
    destination: Tensor | None = None,
) -> Tensor:
    rows, pair_size = upstream.shape
    hidden_size = output_weight.shape[-1]
    channel_blocks = _ceil_div(hidden_size, tile.block_channels)
    gradient = (
        torch.empty((rows, hidden_size), device=upstream.device, dtype=out_dtype)
        if destination is None
        else destination
    )
    if gradient.numel() == 0:
        return gradient
    if rows == 0 or pair_size == 0:
        gradient.zero_()
        return gradient
    launch_program_tiles(
        _project_normalized_gradient,
        _ceil_div(rows, tile.block_rows) * channel_blocks,
        upstream,
        output_weight,
        gradient,
        rows,
        pair_size,
        hidden_size,
        channel_blocks,
        tile.block_rows,
        tile.block_channels,
        tile.block_reduction,
        precision,
        fp16_accumulation,
        output_row_stride=None if gradient.stride(0) == hidden_size else gradient.stride(0),
        num_warps=tile.num_warps,
        num_stages=tile.num_stages,
    )
    return gradient


@triton.jit
def _project_normalized_gradient(
    upstream_ptr,
    output_weight_ptr,
    grad_normalized_ptr,
    num_rows,
    pair_size,
    hidden_size,
    channel_blocks,
    block_rows: tl.constexpr,
    block_channels: tl.constexpr,
    block_reduction: tl.constexpr,
    input_precision: tl.constexpr,
    fp16_accumulation: tl.constexpr,
    output_row_stride=None,
    program_start=None,
) -> None:
    program = tl.cast(_logical_program(program_start), tl.int64)
    rows = (program // channel_blocks) * block_rows + tl.arange(0, block_rows)
    channels = (program % channel_blocks) * block_channels + tl.arange(0, block_channels)
    row_mask = rows < num_rows
    channel_mask = channels < hidden_size
    accumulator = _rows_dot_weight(
        upstream_ptr,
        pair_size,
        1,
        output_weight_ptr,
        rows,
        row_mask,
        channels,
        channel_mask,
        pair_size,
        block_reduction,
        input_precision,
        fp16_accumulation,
        hidden_size,
        True,
    )
    row_stride = hidden_size if output_row_stride is None else output_row_stride
    tl.store(
        grad_normalized_ptr + rows[:, None] * row_stride + channels[None, :],
        accumulator,
        mask=row_mask[:, None] & channel_mask[None, :],
    )
