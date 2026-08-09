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

from functools import lru_cache
from math import prod

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch._prims_common import make_contiguous_strides_for

from oops.core._math import _ceil_div
from oops.runtime import CUDA_MAX_GRID_X, STANDARD_FLOAT_DTYPES, cuda_device_caps

from .kernel import _batch_offset
from .profiles import _dense_average_layout_config


@triton.jit
def _copy_average_layout(
    input_ptr,
    output_ptr,
    groups,
    shared,
    seqs,
    tokens,
    pitch,
    group_shape: tl.constexpr,
    group_strides: tl.constexpr,
    shared_shape: tl.constexpr,
    shared_strides: tl.constexpr,
    heads: tl.constexpr,
    degree: tl.constexpr,
    row_block: tl.constexpr,
    column_block: tl.constexpr,
    unpack: tl.constexpr,
):
    row_count = tl.cast(shared, tl.int64) * seqs
    row_tiles = tl.cdiv(row_count, row_block)
    column_extent = tl.cast(tokens if unpack else pitch, tl.int64)
    column_tiles = tl.cdiv(column_extent * heads * degree, column_block)
    tasks = tl.cast(groups, tl.int64) * row_tiles * column_tiles
    for task in range(tl.program_id(0).to(tl.int64), tasks, tl.num_programs(0).to(tl.int64)):
        tile_row = task % row_tiles
        tile_column = task // row_tiles % column_tiles
        group = task // (row_tiles * column_tiles)
        rows = tile_row * row_block + tl.arange(0, row_block)
        columns = tile_column * column_block + tl.arange(0, column_block)
        token = columns // (heads * degree)
        head = columns // degree % heads
        feature = columns % degree
        batch = _batch_offset(group, group_shape, group_strides)
        prefix = batch + _batch_offset(rows // seqs, shared_shape, shared_strides)
        row_offsets = (prefix * seqs + rows % seqs) * (tl.cast(tokens, tl.int64) * heads * degree)
        regular = row_offsets[:, None] + columns[None, :]
        keyed_base = ((group * heads + head) * pitch + token) * row_count
        keyed = (keyed_base[:, None] + rows[None, :]) * degree + feature[:, None]
        live = (rows[:, None] < row_count) & (token[None, :] < tokens)
        if unpack:
            value = tl.load(input_ptr + keyed, tl.trans(live), other=0)
            tl.store(output_ptr + regular, tl.trans(value), live)
        else:
            value = tl.load(input_ptr + regular, live, other=0)
            physical = (rows[None, :] < row_count) & (token[:, None] < pitch)
            tl.store(output_ptr + keyed, tl.trans(value), physical)


@lru_cache(maxsize=128)
def _average_layout_launch(
    layout: tuple[tuple[int, ...], tuple[int, ...]],
    storage_tokens: int,
    config: tuple[int, int, int],
    unpack: bool,
):
    restored, inverse = layout
    logical = tuple(restored[index] for index in inverse)
    # Prefix strides count logical samples, not elements.
    strides = make_contiguous_strides_for((*logical[:-4], 1, 1, 1, 1))
    permuted = tuple(strides[inverse.index(index)] for index in range(len(inverse)))
    seqs, tokens, heads, degree = logical[-4:]
    head_axis = inverse[-2]
    group_shape, group_strides = restored[:head_axis], permuted[:head_axis]
    shared_shape, shared_strides = restored[head_axis + 2 : -2], permuted[head_axis + 2 : -2]
    grouped, shared = prod(group_shape), prod(shared_shape)
    shape = logical if unpack else (grouped * heads, storage_tokens, shared * seqs * degree)
    row_block, column_block, _ = config
    columns = (tokens if unpack else storage_tokens) * heads * degree
    grid = grouped * _ceil_div(shared * seqs, row_block) * _ceil_div(columns, column_block)
    return (
        shape,
        (min(grid, CUDA_MAX_GRID_X),),
        (
            grouped,
            shared,
            seqs,
            tokens,
            storage_tokens,
            group_shape,
            group_strides,
            shared_shape,
            shared_strides,
            heads,
            degree,
            row_block,
            column_block,
            unpack,
        ),
    )


def _launch_copy_average_layout(
    values: Tensor,
    layout: tuple[tuple[int, ...], tuple[int, ...]],
    storage_tokens: int,
    *,
    unpack: bool,
) -> Tensor | None:
    if values.dtype not in STANDARD_FLOAT_DTYPES or not values.is_contiguous():
        return None
    config = _dense_average_layout_config(cuda_device_caps(values.device))
    shape, grid, arguments = _average_layout_launch(layout, storage_tokens, config, unpack)
    output = torch.empty(shape, dtype=values.dtype, device=values.device)
    src = values.resolve_neg() if values.is_neg() else values
    _copy_average_layout.run(src, output, *arguments, grid=grid, warmup=False, num_warps=config[2])
    return output
