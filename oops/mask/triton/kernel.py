# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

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
def _layout_row(layout, members, program, fields: tl.constexpr):
    # Records cover disjoint, consecutive program ranges.
    low = tl.full((), 0, tl.int64)
    high = tl.cast(members, tl.int64)
    while low < high:
        middle = low + (high - low) // 2
        end = tl.load(layout + middle * fields + fields - 1)
        before_end = program < end
        low = tl.where(before_end, low, middle + 1)
        high = tl.where(before_end, middle, high)
    return layout + low * fields


@triton.jit(do_not_specialize=("members", "program_start"))
def msa_any(
    msa_ptr,
    out_ptr,
    layout,
    members,
    dense_m,
    dense_n,
    row_stride,
    col_stride,
    block_rows: tl.constexpr,
    block_tokens: tl.constexpr,
    NESTED: tl.constexpr = True,
    PREFIX: tl.constexpr = (),
    PREFIX_STRIDES: tl.constexpr = (),
    program_start=None,
):
    program = paged_program_id(program_start)
    if NESTED:
        entry = _layout_row(layout, members, program, _MSA_LAYOUT_FIELDS)
        base_offset = tl.load(entry)
        out_begin = tl.load(entry + 1)
        m = tl.load(entry + 2)
        n = tl.load(entry + 3)
        if row_stride is None:
            row_stride = tl.load(entry + 4)
        else:
            col_stride = tl.load(entry + 4)
        slot = program - tl.load(entry + 5)
    else:
        m = tl.cast(dense_m, tl.int64)
        n = tl.cast(dense_n, tl.int64)
        token_tiles = (n - 1) // block_tokens + 1
        batch = program // token_tiles
        slot = program % token_tiles
        base_offset = row_offset(batch, PREFIX, PREFIX_STRIDES)
        out_begin = batch * n
    row_stride = tl.cast(row_stride, tl.int64)
    col_stride = tl.cast(col_stride, tl.int64)

    col = slot * block_tokens + tl.arange(0, block_tokens).to(tl.int64)
    lanes = tl.arange(0, block_rows).to(tl.int64)
    # OR the physical bytes so even noncanonical bool values need no per-load normalization.
    is_bool: tl.constexpr = msa_ptr.dtype.element_ty == tl.int1
    if is_bool:
        msa_ptr = msa_ptr.to(tl.pointer_type(tl.uint8))
    accum_type: tl.constexpr = tl.uint8 if is_bool else tl.int1
    found = tl.zeros((block_rows, block_tokens), accum_type)
    split = tl.program_id(1).to(tl.int64)
    for first_row in range(split * block_rows, m, tl.num_programs(1) * block_rows):
        row = first_row + lanes
        present = (row < m)[:, None] & (col < n)[None, :]
        values = tl.load(
            msa_ptr + base_offset + row[:, None] * row_stride + col[None, :] * col_stride,
            mask=present,
            other=0,
        )
        if is_bool:
            found |= values
        else:
            found |= _is_nonzero(values)
    result = tl.max(found.to(tl.int32), 0) != 0
    index = out_begin + col
    if tl.num_programs(1) > 1:
        shift = (index % 4).to(tl.int32) * 8
        words = out_ptr.to(tl.pointer_type(tl.int32))
        tl.atomic_or(words + index // 4, 1 << shift, mask=result & (col < n), sem="relaxed")
    else:
        tl.store(out_ptr + index, result, mask=col < n)


@triton.jit(do_not_specialize=("members", "token_stride", "program_start"))
def pair_mask(
    token_ptr,
    out_ptr,
    layout,
    members,
    dense_n,
    token_stride,
    block_rows: tl.constexpr,
    block_cols: tl.constexpr,
    WIDE: tl.constexpr,
    NESTED: tl.constexpr = True,
    PREFIX: tl.constexpr = (),
    PREFIX_STRIDES: tl.constexpr = (),
    program_start=None,
):
    program = paged_program_id(program_start)
    index_type: tl.constexpr = tl.int64 if WIDE else tl.int32
    if NESTED:
        entry = _layout_row(layout, members, program, _PAIR_LAYOUT_FIELDS)
        base_offset = tl.load(entry).to(index_type)
        out_begin = tl.load(entry + 1).to(index_type)
        n = tl.load(entry + 2).to(index_type)
        slot = (program - tl.load(entry + 3)).to(index_type)
    else:
        n = tl.cast(dense_n, index_type)
        tiles_per_batch = tl.cdiv(n, block_rows) * tl.cdiv(n, block_cols)
        batch = program.to(index_type) // tiles_per_batch
        slot = program.to(index_type) % tiles_per_batch
        base_offset = row_offset(batch.to(tl.int64), PREFIX, PREFIX_STRIDES).to(index_type)
        out_begin = batch * n * n

    cols = tl.cdiv(n, block_cols)
    row = (slot // cols) * block_rows + tl.arange(0, block_rows).to(index_type)
    col = (slot % cols) * block_cols + tl.arange(0, block_cols).to(index_type)
    stride = tl.cast(token_stride, index_type)
    a = _is_nonzero(tl.load(token_ptr + base_offset + row * stride, mask=row < n, other=0))
    b = _is_nonzero(tl.load(token_ptr + base_offset + col * stride, mask=col < n, other=0))
    live = (row[:, None] < n) & (col[None, :] < n)
    tl.store(out_ptr + out_begin + row[:, None] * n + col[None, :], a[:, None] & b[None, :], mask=live)
