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

import triton
import triton.language as tl

from oops.core.triton import paged_program_id, row_offset

from .._abi import MSA_LAYOUT_FIELDS, PAIR_LAYOUT_FIELDS

_MSA_LAYOUT_FIELDS = tl.constexpr(MSA_LAYOUT_FIELDS)
_PAIR_LAYOUT_FIELDS = tl.constexpr(PAIR_LAYOUT_FIELDS)


@triton.jit
def _is_nonzero(values):
    if values.dtype.is_floating():
        return (values != 0) | (values != values)
    else:
        return values != 0


@triton.jit
def _layout_row(layout, members, program, fields: tl.constexpr, end_field: tl.constexpr):
    # Records cover disjoint, consecutive program ranges.
    low = tl.full((), 0, tl.int64)
    high = tl.cast(members, tl.int64)
    while low < high:
        middle = low + (high - low) // 2
        end = tl.load(layout + middle * fields + end_field)
        before_end = program < end
        low = tl.where(before_end, low, middle + 1)
        high = tl.where(before_end, middle, high)
    return layout + low * fields


@triton.jit(
    do_not_specialize=("members", "dense_m", "dense_n", "dense_row_stride", "dense_col_stride", "program_start")
)
def msa_any(
    msa_ptr,
    out_ptr,
    layout,
    members,
    dense_m,
    dense_n,
    dense_row_stride,
    dense_col_stride,
    block_rows: tl.constexpr,
    block_tokens: tl.constexpr,
    NESTED: tl.constexpr = True,
    PREFIX: tl.constexpr = (),
    PREFIX_STRIDES: tl.constexpr = (),
    program_start=None,
):
    program = paged_program_id(program_start)
    if NESTED:
        entry = _layout_row(layout, members, program, _MSA_LAYOUT_FIELDS, 7)
        base_offset = tl.load(entry)
        out_begin = tl.load(entry + 1)
        m = tl.load(entry + 2)
        n = tl.load(entry + 3)
        row_stride = tl.load(entry + 4)
        col_stride = tl.load(entry + 5)
        slot = program - tl.load(entry + 6)
    else:
        m = tl.cast(dense_m, tl.int64)
        n = tl.cast(dense_n, tl.int64)
        token_tiles = (n - 1) // block_tokens + 1
        batch = program // token_tiles
        slot = program % token_tiles
        base_offset = row_offset(batch, PREFIX, PREFIX_STRIDES)
        out_begin = batch * n
        row_stride = tl.cast(dense_row_stride, tl.int64)
        col_stride = tl.cast(dense_col_stride, tl.int64)

    col = slot * block_tokens + tl.arange(0, block_tokens).to(tl.int64)
    lanes = tl.arange(0, block_rows).to(tl.int64)
    found = tl.full((block_rows, block_tokens), False, tl.int1)
    for first_row in range(0, m, block_rows):
        row = first_row + lanes
        present = (row < m)[:, None] & (col < n)[None, :]
        values = tl.load(
            msa_ptr + base_offset + row[:, None] * row_stride + col[None, :] * col_stride,
            mask=present,
            other=0,
        )
        found |= _is_nonzero(values)
    result = tl.max(found.to(tl.int32), 0) != 0
    tl.store(out_ptr + out_begin + col, result, mask=col < n)


@triton.jit(do_not_specialize=("members", "dense_n", "token_stride", "program_start"))
def pair_mask(
    token_ptr,
    out_ptr,
    layout,
    members,
    dense_n,
    token_stride,
    block_pairs: tl.constexpr,
    WIDE: tl.constexpr,
    NESTED: tl.constexpr = True,
    PREFIX: tl.constexpr = (),
    PREFIX_STRIDES: tl.constexpr = (),
    program_start=None,
):
    program = paged_program_id(program_start)
    index_type: tl.constexpr = tl.int64 if WIDE else tl.int32
    if NESTED:
        entry = _layout_row(layout, members, program, _PAIR_LAYOUT_FIELDS, 4)
        base_offset = tl.load(entry).to(index_type)
        out_begin = tl.load(entry + 1).to(index_type)
        n = tl.load(entry + 2).to(index_type)
        slot = (program - tl.load(entry + 3)).to(index_type)
    else:
        n_i64 = tl.cast(dense_n, tl.int64)
        tiles_per_batch = (n_i64 * n_i64 - 1) // block_pairs + 1
        batch = program // tiles_per_batch
        slot = (program % tiles_per_batch).to(index_type)
        base_offset = row_offset(batch, PREFIX, PREFIX_STRIDES).to(index_type)
        out_begin = (batch * n_i64 * n_i64).to(index_type)
        n = n_i64.to(index_type)

    index = slot * block_pairs + tl.arange(0, block_pairs).to(index_type)
    live = index < n * n
    stride = tl.cast(token_stride, index_type)
    a = _is_nonzero(tl.load(token_ptr + base_offset + (index // n) * stride, mask=live, other=0))
    b = _is_nonzero(tl.load(token_ptr + base_offset + (index % n) * stride, mask=live, other=0))
    tl.store(out_ptr + out_begin + index, a & b, mask=live)
