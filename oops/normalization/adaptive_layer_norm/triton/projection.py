# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import triton
import triton.language as tl
from torch import Tensor

from oops.core.math import ceil_div
from oops.core.triton import paged_program_id, round_tf32, tile_loop_bound
from oops.runtime.cuda import launch_program_tiles

from .dispatch import _projection_tiles
from .source_owned import CompactPlan


@triton.jit
def _conditioning_projection_backward(
    dq_ptr,
    weight_ptr,
    dc_ptr,
    rows,
    weight_row_stride,
    weight_column_stride,
    projection_width: tl.constexpr,
    conditioning_width: tl.constexpr,
    block: tl.constexpr,
    block_reduction: tl.constexpr,
    precision: tl.constexpr,
    use_tma: tl.constexpr,
    program_start=None,
):
    columns: tl.constexpr = tl.cdiv(conditioning_width, block)
    lane = tl.arange(0, block_reduction).to(tl.int64)
    tile = paged_program_id(program_start)
    m = tile // columns * block + tl.arange(0, block)
    n = tile % columns * block + tl.arange(0, block)
    acc = tl.full((block, block), 0, tl.float32)
    for first in range(0, tile_loop_bound(projection_width, block_reduction), block_reduction):
        if use_tma:
            k = tl.cast(first, tl.int32)
            a = dq_ptr.load([tl.cast(tile // columns * block, tl.int32), k])
            b = weight_ptr.load([k, tl.cast(tile % columns * block, tl.int32)])
        else:
            k = first + lane
            live = k < projection_width
            a = tl.load(
                dq_ptr + m[:, None] * projection_width + k[None, :],
                (m < rows)[:, None] & live[None, :],
                0,
            )
            b = tl.load(
                weight_ptr + k[:, None] * weight_row_stride + n[None, :] * weight_column_stride,
                live[:, None] & (n < conditioning_width)[None, :],
                0,
            )
        if precision == "tf32":
            a, b = round_tf32(a), round_tf32(b)
        acc = tl.dot(a, b, acc, input_precision=precision)
    dc = dc_ptr + m[:, None] * conditioning_width + n[None, :]
    tl.store(dc, acc, (m < rows)[:, None] & (n < conditioning_width)[None, :])


def _launch_conditioning_projection_backward(
    dq: Tensor,
    weight: Tensor,
    dc: Tensor,
    precision: str,
    plan: CompactPlan,
) -> None:
    rows, projection_width = dq.shape
    conditioning_width = plan.problem.conditioning_size
    tile = plan.backward.projection_tile
    tiles = ceil_div(rows, tile) * ceil_div(conditioning_width, tile)
    reduction = plan.backward.projection_reduction
    dq_tiles, weight_tiles, use_tma = _projection_tiles(dq, weight, [tile, reduction], [reduction, tile])
    launch_program_tiles(
        _conditioning_projection_backward,
        tiles,
        dq_tiles,
        weight_tiles,
        dc,
        rows,
        *weight.stride(),
        projection_width,
        conditioning_width,
        tile,
        reduction,
        precision,
        use_tma,
        num_warps=plan.backward.projection_num_warps,
    )
