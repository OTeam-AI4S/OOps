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

r"""Shared two-stage reduction of dense projection weight gradients."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, overload

import torch
import triton
import triton.language as tl
from torch import Tensor

from oops.core._math import _ceil_div
from oops.core.triton import negate_float_bits, round_tf32

from .cuda import CUDA_MAX_GRID_X, CUDA_MAX_GRID_YZ, cuda_device_caps
from .precision import supported_triton_dot_precision


@dataclass(frozen=True, slots=True)
class WeightGradientConfig:
    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int


_DEFAULT = WeightGradientConfig(block_m=64, block_n=64, block_k=32, num_warps=4, num_stages=2)
_WORKSPACE_BYTES = 64 << 20
_MAX_REDUCTION_TILES = 8192
_DOT_TYPES = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
    torch.float64: tl.float64,
}


@overload
def dense_weight_gradient(
    upstream: Tensor,
    input: Tensor,
    *,
    input_precision: str,
    config: WeightGradientConfig = _DEFAULT,
    dot_dtype: torch.dtype | None = None,
    fp16_acc: bool = False,
    accumulator: Tensor | None = None,
    output_dtype: torch.dtype = torch.float32,
    paired: Literal[False] = False,
) -> Tensor: ...


@overload
def dense_weight_gradient(
    upstream: Tensor,
    input: Tensor,
    *,
    input_precision: str,
    config: WeightGradientConfig = _DEFAULT,
    accumulator: tuple[Tensor, Tensor] | None = None,
    output_dtype: torch.dtype = torch.float32,
    paired: Literal[True],
) -> tuple[Tensor, Tensor]: ...


def dense_weight_gradient(
    upstream: Tensor,
    input: Tensor,
    *,
    input_precision: str,
    config: WeightGradientConfig = _DEFAULT,
    dot_dtype: torch.dtype | None = None,
    fp16_acc: bool = False,
    accumulator: Tensor | tuple[Tensor, Tensor] | None = None,
    output_dtype: torch.dtype = torch.float32,
    paired: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    r"""Compute a dense weight gradient ``upstream.T @ input``."""
    rows, outputs = upstream.shape
    inputs = input.shape[1]
    device = input.device
    result: Tensor | tuple[Tensor, Tensor]
    if accumulator is not None:
        result = accumulator
    else:
        allocate = torch.empty if rows else torch.zeros
        if paired:
            result = (
                allocate((outputs // 2, inputs), device=device, dtype=output_dtype),
                allocate((outputs // 2, inputs), device=device, dtype=output_dtype),
            )
        else:
            result = allocate((outputs, inputs), device=device, dtype=output_dtype)
    if rows == 0 or outputs == 0 or inputs == 0:
        return result

    out_first, out_second = result if isinstance(result, tuple) else (result, None)
    target = cuda_device_caps(device)
    resolved_precision = supported_triton_dot_precision(input_precision, target)
    dtype = upstream.dtype if dot_dtype is None else dot_dtype
    partial_dtype = torch.float64 if dtype is torch.float64 else torch.float32
    block_out, block_in, block_red = config.block_m, config.block_n, config.block_k
    tiles = _ceil_div(outputs, block_out) * _ceil_div(inputs, block_in)
    tile_elements = block_out * block_in
    tile_bytes = tile_elements * partial_dtype.itemsize
    # Bound the loop length even when the output grid already covers the device.
    programs = 2 * (target.resources.multiprocessor_count or 1)
    splits = max(
        1,
        min(
            max(_ceil_div(programs, tiles), _ceil_div(_ceil_div(rows, block_red), _MAX_REDUCTION_TILES)),
            _ceil_div(rows, 1024),
            _WORKSPACE_BYTES // tile_bytes,
            CUDA_MAX_GRID_YZ,
        ),
    )
    batch_tiles = min(tiles, max(1, _WORKSPACE_BYTES // (splits * tile_bytes)), CUDA_MAX_GRID_X)
    split_block = triton.next_power_of_2(splits)
    finish_elements = min(tile_elements, 1024, max(1, 16384 // split_block))
    partial = (
        torch.empty((splits, batch_tiles, tile_elements), device=device, dtype=partial_dtype) if splits > 1 else None
    )
    negative_product = upstream.is_neg() != input.is_neg()

    for tile_begin in range(0, tiles, batch_tiles):
        count = min(batch_tiles, tiles - tile_begin)
        _dense_weight_partials[(count, splits)](
            upstream,
            input,
            partial if partial is not None else out_first,
            out_first,
            out_second if out_second is not None else out_first,
            rows,
            tile_begin,
            count,
            upstream.stride(0),
            upstream.stride(1),
            input.stride(0),
            input.stride(1),
            OUTPUTS=outputs,
            INPUTS=inputs,
            SPLITS=splits,
            BLOCK_OUT=block_out,
            BLOCK_IN=block_in,
            BLOCK_RED=block_red,
            DOT_DTYPE=_DOT_TYPES[dtype],
            INPUT_PRECISION=resolved_precision,
            FP16_ACC=fp16_acc and dtype is torch.float16,
            ACCUMULATE=accumulator is not None,
            PAIRED=paired,
            NEGATIVE_PRODUCT=negative_product,
            num_warps=config.num_warps,
            num_stages=config.num_stages,
        )
        if partial is None:
            continue
        _dense_finish_weight_gradient[(count, tile_elements // finish_elements)](
            partial,
            out_first,
            out_second if out_second is not None else out_first,
            tile_begin,
            count,
            OUTPUTS=outputs,
            INPUTS=inputs,
            SPLITS=splits,
            SPLIT_BLOCK=split_block,
            BLOCK_OUT=block_out,
            BLOCK_IN=block_in,
            ELEMENT_BLOCK=finish_elements,
            ACCUMULATE=accumulator is not None,
            PAIRED=paired,
            num_warps=4,
        )
    return result


@triton.jit
def _store_dense_weight_gradient(
    result,
    out_ptr,
    up_out_ptr,
    row,
    col,
    OUTPUTS: tl.constexpr,
    INPUTS: tl.constexpr,
    ACCUMULATE: tl.constexpr,
    PAIRED: tl.constexpr,
):
    active = (row < OUTPUTS) & (col < INPUTS)
    if PAIRED:
        hidden: tl.constexpr = OUTPUTS // 2
        is_gate = row < hidden
        target_ptr = tl.where(is_gate, out_ptr, up_out_ptr)
        logical_row = tl.where(is_gate, row, row - hidden)
        address = logical_row.to(tl.int64) * INPUTS + col.to(tl.int64)
    else:
        target_ptr = out_ptr
        address = row.to(tl.int64) * INPUTS + col.to(tl.int64)
    if ACCUMULATE:
        result += tl.load(target_ptr + address, mask=active, other=0.0).to(result.dtype)
    tl.store(target_ptr + address, result.to(out_ptr.dtype.element_ty), mask=active)


@triton.jit(do_not_specialize=["M", "tile_begin", "batch_tiles"])
def _dense_weight_partials(
    upstream_ptr,
    input_ptr,
    partial_ptr,
    out_ptr,
    up_out_ptr,
    M,
    tile_begin,
    batch_tiles,
    upstream_row_stride,
    upstream_col_stride,
    input_row_stride,
    input_col_stride,
    OUTPUTS: tl.constexpr,
    INPUTS: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
    BLOCK_IN: tl.constexpr,
    BLOCK_RED: tl.constexpr,
    DOT_DTYPE: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    FP16_ACC: tl.constexpr,
    ACCUMULATE: tl.constexpr,
    PAIRED: tl.constexpr,
    NEGATIVE_PRODUCT: tl.constexpr,
) -> None:
    local_tile = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1).to(tl.int64)
    tile = tile_begin.to(tl.int64) + local_tile
    in_tiles: tl.constexpr = triton.cdiv(INPUTS, BLOCK_IN)
    out_tile = tile // in_tiles
    in_tile = tile % in_tiles
    out_cols = out_tile * BLOCK_OUT + tl.arange(0, BLOCK_OUT).to(tl.int64)
    in_cols = in_tile * BLOCK_IN + tl.arange(0, BLOCK_IN).to(tl.int64)
    red_lanes = tl.arange(0, BLOCK_RED).to(tl.int64)

    acc_ty: tl.constexpr = tl.float64 if DOT_DTYPE == tl.float64 else tl.float16 if FP16_ACC else tl.float32
    result = tl.zeros((BLOCK_OUT, BLOCK_IN), dtype=acc_ty)
    total_steps = tl.cdiv(tl.cast(M, tl.int64), SPLITS * BLOCK_RED)
    for step in range(total_steps):
        row_start = (tl.cast(step, tl.int64) * SPLITS + split) * BLOCK_RED
        rows = row_start + red_lanes
        up_mask = (rows[None, :] < M) & (out_cols[:, None] < OUTPUTS)
        in_mask = (rows[:, None] < M) & (in_cols[None, :] < INPUTS)
        up_val = tl.load(
            upstream_ptr + rows[None, :] * upstream_row_stride + out_cols[:, None] * upstream_col_stride,
            mask=up_mask,
            other=0.0,
        ).to(DOT_DTYPE)
        in_val = tl.load(
            input_ptr + rows[:, None] * input_row_stride + in_cols[None, :] * input_col_stride,
            mask=in_mask,
            other=0.0,
        ).to(DOT_DTYPE)
        if INPUT_PRECISION == "tf32":
            up_val, in_val = round_tf32(up_val), round_tf32(in_val)
        if DOT_DTYPE == tl.float64:
            result += tl.dot(up_val, in_val, input_precision="ieee", out_dtype=tl.float64)
        else:
            result = tl.dot(up_val, in_val, result, input_precision=INPUT_PRECISION, out_dtype=acc_ty)

    if NEGATIVE_PRODUCT:
        result = tl.where(result == 0.0, result, negate_float_bits(result))

    if SPLITS == 1:
        _store_dense_weight_gradient(
            result,
            out_ptr,
            up_out_ptr,
            out_cols[:, None],
            in_cols[None, :],
            OUTPUTS,
            INPUTS,
            ACCUMULATE,
            PAIRED,
        )
        return

    tile_area: tl.constexpr = BLOCK_OUT * BLOCK_IN
    address = (
        (split * batch_tiles.to(tl.int64) + local_tile) * tile_area
        + tl.arange(0, BLOCK_OUT)[:, None].to(tl.int64) * BLOCK_IN
        + tl.arange(0, BLOCK_IN)[None, :].to(tl.int64)
    )
    tl.store(partial_ptr + address, result)


@triton.jit(do_not_specialize=["tile_begin", "batch_tiles"])
def _dense_finish_weight_gradient(
    partial_ptr,
    out_ptr,
    up_out_ptr,
    tile_begin,
    batch_tiles,
    OUTPUTS: tl.constexpr,
    INPUTS: tl.constexpr,
    SPLITS: tl.constexpr,
    SPLIT_BLOCK: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
    BLOCK_IN: tl.constexpr,
    ELEMENT_BLOCK: tl.constexpr,
    ACCUMULATE: tl.constexpr,
    PAIRED: tl.constexpr,
) -> None:
    local_tile = tl.program_id(0).to(tl.int64)
    tile_area: tl.constexpr = BLOCK_OUT * BLOCK_IN
    elements = tl.arange(0, ELEMENT_BLOCK).to(tl.int64)
    if ELEMENT_BLOCK < tile_area:
        elements += tl.program_id(1).to(tl.int64) * ELEMENT_BLOCK
    splits = tl.arange(0, SPLIT_BLOCK).to(tl.int64)
    address = (splits[:, None] * batch_tiles.to(tl.int64) + local_tile) * tile_area + elements[None, :]
    partials = tl.load(partial_ptr + address, mask=splits[:, None] < SPLITS, other=0.0)
    reduced = tl.sum(partials, axis=0)

    tile = tile_begin.to(tl.int64) + local_tile
    in_tiles: tl.constexpr = triton.cdiv(INPUTS, BLOCK_IN)
    row = (tile // in_tiles) * BLOCK_OUT + elements // BLOCK_IN
    col = (tile % in_tiles) * BLOCK_IN + elements % BLOCK_IN
    _store_dense_weight_gradient(
        reduced,
        out_ptr,
        up_out_ptr,
        row,
        col,
        OUTPUTS,
        INPUTS,
        ACCUMULATE,
        PAIRED,
    )
