# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from functools import lru_cache
from math import prod

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch._prims_common import make_contiguous_strides_for

from oops.core.math import ceil_div
from oops.core.triton import negate_float_bits, paged_program_id, row_offset
from oops.runtime import CUDA_MAX_GRID_X, STANDARD_FLOAT_DTYPES, cuda_device_caps
from oops.runtime.cuda import launch_program_tiles

from .kernel import _batch_offset
from .profiles import _dense_average_layout_config


@triton.jit
def _copy_msa_rows(
    source,
    target,
    shape,
    strides,
    rows,
    width,
    unpack: tl.constexpr,
    negative: tl.constexpr,
    block_rows: tl.constexpr,
    block_cols: tl.constexpr,
    program_start=None,
):
    tile = paged_program_id(program_start)
    columns = tl.cdiv(tl.cast(width, tl.int64), block_cols)
    row = tile // columns * block_rows + tl.arange(0, block_rows)
    col = tile % columns * block_cols + tl.arange(0, block_cols)
    compact = row[:, None] * width + col[None, :]
    strided = row_offset(row, shape, strides[:-1])[:, None] + col[None, :] * strides[-1]
    live = (row[:, None] < rows) & (col[None, :] < width)
    x = tl.load(source + (compact if unpack else strided), live, other=0)
    if negative:
        x = negate_float_bits(x)
    tl.store(target + (strided if unpack else compact), x, live)


def copy_msa_rows(source: Tensor, target: Tensor) -> None:
    r"""Copy a strided MSA panel to or from contiguous row storage."""
    unpack = not target.is_contiguous()
    operand = target if unpack else source
    width = operand.shape[-1]
    rows = operand.numel() // width
    block_rows, block_cols, warps = _dense_average_layout_config(cuda_device_caps(source.device))
    launch_program_tiles(
        _copy_msa_rows,
        ceil_div(rows, block_rows) * ceil_div(width, block_cols),
        source,
        target,
        tuple(operand.shape[:-1]),
        operand.stride(),
        rows,
        width,
        unpack,
        source.is_neg(),
        block_rows,
        block_cols,
        num_warps=warps,
    )


@triton.jit
def _copy_average_layout(
    input_ptr,
    output_ptr,
    groups,
    shared,
    seqs,
    tokens,
    group_shape: tl.constexpr,
    group_strides: tl.constexpr,
    shared_shape: tl.constexpr,
    shared_strides: tl.constexpr,
    heads: tl.constexpr,
    degree: tl.constexpr,
    row_block: tl.constexpr,
    column_block: tl.constexpr,
    token_major: tl.constexpr,
):
    row_count = tl.cast(shared, tl.int64) * seqs
    row_tiles = tl.cdiv(row_count, row_block)
    column_extent = tl.cast(tokens, tl.int64)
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
        if token_major:
            row_offsets = (prefix * tokens * seqs + rows % seqs) * heads * degree
            column_offsets = (token * seqs * heads + head) * degree + feature
        else:
            row_offsets = (prefix * seqs + rows % seqs) * (tl.cast(tokens, tl.int64) * heads * degree)
            column_offsets = columns
        regular = row_offsets[:, None] + column_offsets[None, :]
        keyed_base = ((group * heads + head) * tokens + token) * row_count
        keyed = (keyed_base[:, None] + rows[None, :]) * degree + feature[:, None]
        live = (rows[:, None] < row_count) & (token[None, :] < tokens)
        value = tl.load(input_ptr + keyed, tl.trans(live), other=0)
        tl.store(output_ptr + regular, tl.trans(value), live)


@lru_cache(maxsize=128)
def _average_layout_launch(
    layout: tuple[tuple[int, ...], tuple[int, ...]],
    config: tuple[int, int, int],
    token_major: bool,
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
    shape = (*logical[:-4], tokens, seqs, heads, degree) if token_major else logical
    row_block, column_block, _ = config
    columns = tokens * heads * degree
    grid = grouped * ceil_div(shared * seqs, row_block) * ceil_div(columns, column_block)
    return (
        shape,
        (min(grid, CUDA_MAX_GRID_X),),
        (
            grouped,
            shared,
            seqs,
            tokens,
            group_shape,
            group_strides,
            shared_shape,
            shared_strides,
            heads,
            degree,
            row_block,
            column_block,
            token_major,
        ),
    )


def _launch_copy_average_layout(
    values: Tensor,
    layout: tuple[tuple[int, ...], tuple[int, ...]],
    *,
    token_major: bool,
) -> Tensor | None:
    if values.dtype not in STANDARD_FLOAT_DTYPES or not values.is_contiguous():
        return None
    config = _dense_average_layout_config(cuda_device_caps(values.device))
    shape, grid, arguments = _average_layout_launch(layout, config, token_major)
    output = torch.empty(shape, dtype=values.dtype, device=values.device)
    src = values.resolve_neg() if values.is_neg() else values
    _copy_average_layout.run(src, output, *arguments, grid=grid, warmup=False, num_warps=config[2])
    return output
