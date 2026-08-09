# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Shared two-stage reduction of dense projection weight gradients."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, overload

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.tools.tensor_descriptor import TensorDescriptor

from oops.core import TargetDescriptor, TargetSelector
from oops.core.math import ceil_div
from oops.core.triton import negate_float_bits, round_tf32

from .cuda import CUDA_MAX_GRID_X, CUDA_MAX_GRID_YZ, INT32_MAX, can_map_tma_matrix, cuda_device_caps
from .dtypes import HALF_DTYPES
from .precision import supported_triton_dot_precision


@dataclass(frozen=True, slots=True)
class WeightGradientConfig:
    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int
    fit_split_grid: bool = field(default=False, kw_only=True)


DEFAULT_WEIGHT_GRADIENT_CONFIG = WeightGradientConfig(block_m=64, block_n=64, block_k=32, num_warps=4, num_stages=2)
_WORKSPACE_BYTES = 64 << 20
_MAX_REDUCTION_TILES = 8192
_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))
_DOT_TYPES = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
    torch.float64: tl.float64,
}


def weight_gradient_workspace_bytes(
    rows: int,
    outputs: int,
    inputs: int,
    config: WeightGradientConfig,
    target: TargetDescriptor,
    partial_dtype: torch.dtype = torch.float32,
) -> int:
    r"""Bound partial storage for a weight gradient with at most ``rows`` input rows."""
    if rows == 0 or outputs == 0 or inputs == 0:
        return 0
    tiles, splits, _, tile_elements = _weight_gradient_tiles(rows, outputs, inputs, config, target, partial_dtype)
    # Splits grow monotonically with rows, but paging rounds down to a whole number of tiles.
    return min(_WORKSPACE_BYTES, tiles * splits * tile_elements * partial_dtype.itemsize) if splits > 1 else 0


@overload
def dense_weight_gradient(
    upstream: Tensor,
    input: Tensor,
    *,
    input_precision: str,
    config: WeightGradientConfig = DEFAULT_WEIGHT_GRADIENT_CONFIG,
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
    config: WeightGradientConfig = DEFAULT_WEIGHT_GRADIENT_CONFIG,
    accumulator: tuple[Tensor, Tensor] | None = None,
    output_dtype: torch.dtype = torch.float32,
    paired: Literal[True],
) -> tuple[Tensor, Tensor]: ...


def dense_weight_gradient(
    upstream: Tensor,
    input: Tensor,
    *,
    input_precision: str,
    config: WeightGradientConfig = DEFAULT_WEIGHT_GRADIENT_CONFIG,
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
    tiles, splits, batch_tiles, tile_elements = _weight_gradient_tiles(
        rows, outputs, inputs, config, target, partial_dtype
    )
    split_block = triton.next_power_of_2(splits)
    finish_elements = min(tile_elements, 1024, max(1, 16384 // split_block))
    partial = (
        torch.empty((splits, batch_tiles, tile_elements), device=device, dtype=partial_dtype) if splits > 1 else None
    )
    negative_product = upstream.is_neg() != input.is_neg()
    # The last group of interleaved K tiles can start past the end of the matrix.
    # Keep even the zero-filled TMA loads within the signed coordinate range.
    use_tma = (
        _SM90.matches(target)
        and upstream.dtype == input.dtype == dtype
        and dtype in HALF_DTYPES
        and rows <= INT32_MAX - splits * block_red
        and can_map_tma_matrix(upstream)
        and can_map_tma_matrix(input)
    )
    lhs = TensorDescriptor.from_tensor(upstream, [block_red, block_out]) if use_tma else upstream
    rhs = TensorDescriptor.from_tensor(input, [block_red, block_in]) if use_tma else input

    for tile_begin in range(0, tiles, batch_tiles):
        count = min(batch_tiles, tiles - tile_begin)
        num_stages = config.num_stages
        if use_tma and splits > 1 and config.fit_split_grid:
            # Fit the split tiles into one wave when both operands can be double-buffered.
            blocks_per_sm = ceil_div(count * splits, target.resources.multiprocessor_count or 1)
            stage_bytes = (block_out + block_in) * block_red * dtype.itemsize
            shared = target.resources.shared_memory_per_multiprocessor or 0
            capacity = shared // (blocks_per_sm * stage_bytes)
            if capacity >= 2:
                num_stages = min(num_stages, capacity)
        _dense_weight_partials[(count, splits)](
            lhs,
            rhs,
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
            USE_TMA=use_tma,
            num_warps=config.num_warps,
            num_stages=num_stages,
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


def _weight_gradient_tiles(
    rows: int,
    outputs: int,
    inputs: int,
    config: WeightGradientConfig,
    target: TargetDescriptor,
    partial_dtype: torch.dtype,
) -> tuple[int, int, int, int]:
    block_out, block_in, block_red = config.block_m, config.block_n, config.block_k
    tiles = ceil_div(outputs, block_out) * ceil_div(inputs, block_in)
    tile_elements = block_out * block_in
    tile_bytes = tile_elements * partial_dtype.itemsize
    # Bound the loop length even when the output grid already covers the device.
    programs = 2 * (target.resources.multiprocessor_count or 1)
    splits = max(
        1,
        min(
            max(ceil_div(programs, tiles), ceil_div(ceil_div(rows, block_red), _MAX_REDUCTION_TILES)),
            ceil_div(rows, 1024),
            _WORKSPACE_BYTES // tile_bytes,
            CUDA_MAX_GRID_YZ,
        ),
    )
    # A single split writes directly to the result and needs no workspace pages.
    batch_tiles = min(tiles, CUDA_MAX_GRID_X)
    if splits > 1:
        batch_tiles = min(batch_tiles, _WORKSPACE_BYTES // (splits * tile_bytes))
    return tiles, splits, batch_tiles, tile_elements


@triton.jit
def _store_dense_weight_gradient(
    result,
    out_ptr,
    up_out_ptr,
    row,
    col,
    row_start,
    BLOCK_OUT: tl.constexpr,
    OUTPUTS: tl.constexpr,
    INPUTS: tl.constexpr,
    ACCUMULATE: tl.constexpr,
    PAIRED: tl.constexpr,
):
    active = (row < OUTPUTS) & (col < INPUTS)
    if PAIRED:
        hidden: tl.constexpr = OUTPUTS // 2
        # Only tiles straddling the gate/up boundary need a pointer per row.
        if hidden % BLOCK_OUT == 0:
            is_gate = row_start < hidden
        else:
            is_gate = row < hidden
        target_ptr = tl.where(is_gate, out_ptr, up_out_ptr)
        logical_row = tl.where(is_gate, row, row - hidden)
        address = logical_row.to(tl.int64) * INPUTS + col.to(tl.int64)
    else:
        target_ptr = out_ptr
        address = row.to(tl.int64) * INPUTS + col.to(tl.int64)
    if ACCUMULATE:
        previous = tl.load(target_ptr + address, mask=active, other=0.0)
        if result.dtype == tl.float16 and previous.dtype == tl.float32:
            result = result.to(tl.float32)
        result += previous.to(result.dtype)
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
    USE_TMA: tl.constexpr,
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
        if USE_TMA:
            k = row_start.to(tl.int32)
            up_val = tl.trans(upstream_ptr.load([k, (out_tile * BLOCK_OUT).to(tl.int32)]))
            in_val = input_ptr.load([k, (in_tile * BLOCK_IN).to(tl.int32)])
        else:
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
            out_tile * BLOCK_OUT,
            BLOCK_OUT,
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
        (tile // in_tiles) * BLOCK_OUT,
        BLOCK_OUT,
        OUTPUTS,
        INPUTS,
        ACCUMULATE,
        PAIRED,
    )
