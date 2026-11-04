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

from oops.core.triton import keyed_scan_add
from oops.runtime import cuda_device_context, plain_tensor_call
from oops.runtime.cuda import launch_program_tiles

from .sorting import _inclusive_cumsum_inplace


@triton.jit(do_not_specialize=["edges", "columns"])
def _postsort(
    ROWS,
    COLS,
    ORDER,
    SORTED_ROWS,
    SORTED_COLS,
    INVERSE,
    ROW_OFFSETS,
    BOUNDARIES,
    edges,
    columns,
    RS: tl.constexpr,
    CS: tl.constexpr,
    OS: tl.constexpr,
    BLOCK: tl.constexpr,
    program_start=None,
):
    lane = tl.arange(0, BLOCK)
    program = tl.program_id(0).to(tl.int64)
    if program_start is not None:
        program += tl.cast(program_start, tl.int64)
    position = program * BLOCK + lane
    valid = position < edges
    original = tl.load(ORDER + position * OS, valid, other=0).to(tl.int64)
    row = tl.load(ROWS + original * RS, valid, other=-1).to(tl.int64)
    column = tl.load(COLS + original * CS, valid, other=0)
    tl.store(SORTED_ROWS + position, row, valid)
    tl.store(SORTED_COLS + position, column, valid)
    tl.store(INVERSE + original, position, valid)
    _, count = tl.associative_scan((row, tl.full((BLOCK,), 1, tl.int32)), 0, keyed_scan_add)
    following = tl.gather(row, tl.minimum(lane + 1, BLOCK - 1), 0)
    endpoint = valid & ((lane == BLOCK - 1) | (row != following))
    tl.atomic_add(ROW_OFFSETS + row + 1, count.to(tl.int64), endpoint)

    live_column = position <= columns
    low = tl.zeros((BLOCK,), tl.int64)
    high = tl.full((BLOCK,), edges, tl.int64)
    while tl.sum(((low < high) & live_column).to(tl.int32), 0) > 0:
        active = (low < high) & live_column
        middle = low + (high - low) // 2
        key = tl.load(COLS + middle * CS, active, other=0).to(tl.int64)
        right = key < position
        low = tl.where(active & right, middle + 1, low)
        high = tl.where(active & ~right, middle, high)
    tl.store(BOUNDARIES + position, low, live_column)


def _run(rows, columns, order, num_rows, num_columns):
    with cuda_device_context(rows.device):
        rows, columns, order = rows.resolve_neg(), columns.resolve_neg(), order.resolve_neg()
        edges = rows.shape[0]
        programs = triton.cdiv(max(edges, num_columns + 1), 256)
        sorted_rows = torch.empty((edges,), device=rows.device, dtype=torch.int64)
        sorted_columns = columns.new_empty((edges,))
        inverse = torch.empty_like(sorted_rows)
        offsets = torch.zeros((num_rows + 1,), device=rows.device, dtype=torch.int64)
        boundaries = torch.empty((num_columns + 1,), device=rows.device, dtype=torch.int64)
        launch_program_tiles(
            _postsort,
            programs,
            rows,
            columns,
            order,
            sorted_rows,
            sorted_columns,
            inverse,
            offsets,
            boundaries,
            edges,
            num_columns,
            rows.stride(0),
            columns.stride(0),
            order.stride(0),
            256,
            num_warps=4,
        )
        _inclusive_cumsum_inplace(offsets[1:])
        return sorted_rows, sorted_columns, inverse, offsets, boundaries


@torch.library.custom_op("oops::_csr_column_sorted_metadata", mutates_args=(), device_types="cuda")
def _metadata(
    rows: Tensor, columns: Tensor, order: Tensor, num_rows: int, num_columns: int
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    return _run(rows, columns, order, num_rows, num_columns)


@_metadata.register_fake
def _metadata_fake(rows, columns, order, num_rows, num_columns):
    del order
    edges = rows.shape[0]
    return (
        rows.new_empty((edges,), dtype=torch.int64),
        columns.new_empty((edges,)),
        rows.new_empty((edges,), dtype=torch.int64),
        rows.new_empty((num_rows + 1,), dtype=torch.int64),
        rows.new_empty((num_columns + 1,), dtype=torch.int64),
    )


def _column_sorted_metadata(rows, columns, order, num_rows, num_columns):
    operation = _run if plain_tensor_call(rows, columns, order) else _metadata
    return operation(rows, columns, order, num_rows, num_columns)
