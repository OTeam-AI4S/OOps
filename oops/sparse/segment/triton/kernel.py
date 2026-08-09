# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import triton
import triton.language as tl

from oops.core.triton import negate_float_bits

from ...csr.triton.indexing import load_row_offset


@triton.jit
def _clear_uncovered_edges(
    offsets_ptr,
    output_ptr,
    num_edges,
    num_segments,
    features,
    segment,
    part,
    segment_parts: tl.constexpr,
    columns,
    rows,
    block_edges: tl.constexpr,
    offset_stride: tl.constexpr = 1,
    offsets_negative: tl.constexpr = False,
):
    if segment == 0 and part == 0:
        first = load_row_offset(offsets_ptr, 0, True, num_edges, offsets_negative, offset_stride)
        for begin in range(0, first, block_edges):
            edges = begin + rows
            tl.store(
                output_ptr + edges[:, None] * features + columns[None, :],
                0,
                mask=(edges < first)[:, None] & (columns < features)[None, :],
            )
    if segment == num_segments - 1 and part == segment_parts - 1:
        last = load_row_offset(offsets_ptr, num_segments, True, num_edges, offsets_negative, offset_stride)
        for begin in range(last, num_edges, block_edges):
            edges = begin + rows
            tl.store(
                output_ptr + edges[:, None] * features + columns[None, :],
                0,
                mask=(edges < num_edges)[:, None] & (columns < features)[None, :],
            )


@triton.jit
def _load_affine(pointer, row, address, live, other, dtype: tl.constexpr, negative: tl.constexpr):
    row_stride, columns = address
    fill = tl.cast(other, pointer.dtype.element_ty)
    if negative:
        fill = negate_float_bits(fill)
    value = tl.load(pointer + row * row_stride + columns, live, fill).to(dtype)
    return negate_float_bits(value) if negative else value


@triton.jit
def _softmax_online_statistics(
    logits_ptr,
    start,
    stop,
    features,
    columns,
    rows,
    use_float64: tl.constexpr,
    block_features: tl.constexpr,
    block_edges: tl.constexpr,
    broadcast_logits: tl.constexpr,
    values_address,
    values_negative: tl.constexpr,
):
    maximum = tl.full((block_features,), -float("inf"), tl.float64 if use_float64 else tl.float32)
    denominator = tl.full((block_features,), 0, tl.float64 if use_float64 else tl.float32)
    logits = tl.full((block_edges, block_features), 0, maximum.dtype)
    terms = tl.full((block_edges, block_features), 0, maximum.dtype)
    if broadcast_logits:
        shared = tl.load(logits_ptr + columns, columns < features, -float("inf")).to(maximum.dtype)
    for begin in range(start, stop, block_edges):
        edges = begin + rows
        live = (edges < stop)[:, None] & (columns < features)[None, :]
        if broadcast_logits:
            logits = tl.where(live, shared[None, :], -float("inf"))
        elif values_address is not None:
            logits = _load_affine(
                logits_ptr, edges[:, None], values_address, live, -float("inf"), maximum.dtype, values_negative
            )
        else:
            logits = tl.load(logits_ptr + edges[:, None] * features + columns[None, :], mask=live, other=-float("inf"))
            logits = logits.to(maximum.dtype)
        next_max = tl.maximum(maximum, tl.max(logits, 0))
        safe_max = tl.where(next_max == -float("inf"), 0, next_max)
        scale = tl.exp(maximum - safe_max)
        terms = tl.where(live, tl.exp(logits - safe_max[None, :]), 0)
        denominator = denominator * scale + tl.sum(terms, 0)
        maximum = next_max
    return maximum, denominator, logits, terms
