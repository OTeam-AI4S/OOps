# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Batched matrix products with strided operands and optional in-place accumulation."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.tools.tensor_descriptor import TensorDescriptor

from oops.core import (
    CoreLaunchContext,
    CoreLaunchRule,
    CoreTileConfig,
    LaunchProfile,
    LaunchProfileDelta,
    TargetProfile,
    TargetSelector,
    select_core_tile,
)
from oops.core.math import ceil_div
from oops.core.triton import paged_program_id, round_tf32

from .cuda import can_map_tma_matrix, cuda_device_caps, launch_program_tiles
from .dtypes import HALF_DTYPES
from .operands import resolve_neg_preserving_broadcast
from .precision import supported_triton_dot_precision

_DOT_TYPES = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
    torch.float64: tl.float64,
}

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))
_GENERIC = LaunchProfile[CoreLaunchContext, CoreTileConfig](
    CoreTileConfig("bmm", 64, 64, 32, num_stages=2),
    rules=(
        CoreLaunchRule(CoreTileConfig("bmm_double", 32, 32, 16, num_stages=1), dtypes=(torch.float64,)),
        CoreLaunchRule(
            CoreTileConfig("bmm_half", 128, 128, 32, num_stages=4),
            min_rows=96,
            min_channels=96,
            min_reduction=128,
            min_contraction_work=128 * 128 * 256 * 128,
            dtypes=HALF_DTYPES,
        ),
    ),
)
_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[CoreLaunchContext, CoreTileConfig](
            rules=(
                CoreLaunchRule(
                    CoreTileConfig("bmm_half_wide", 128, 256, 64, num_warps=8, num_stages=3),
                    min_rows=96,
                    min_channels=192,
                    min_reduction=128,
                    min_elements=128 * 256 * 128,
                    dtypes=HALF_DTYPES,
                ),
                CoreLaunchRule(
                    CoreTileConfig("bmm_half_square", 128, 128, 64, num_stages=3),
                    min_rows=96,
                    min_channels=96,
                    min_reduction=128,
                    dtypes=HALF_DTYPES,
                ),
            ),
        ),
    ),
)


def triton_strided_bmm(
    a: Tensor,
    b: Tensor,
    *,
    out: Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    dot_dtype: torch.dtype | None = None,
    bias: Tensor | None = None,
    precision: str = "ieee",
    fp16_acc: bool = False,
    accumulate: bool = False,
    tile: CoreTileConfig | None = None,
) -> Tensor:
    r"""Multiply strided matrices, adding the bias and previous output after reduction."""
    a = resolve_neg_preserving_broadcast(a)
    b = resolve_neg_preserving_broadcast(b)
    is_2d = a.ndim == 2
    if is_2d:
        a = a.unsqueeze(0)
        b = b.unsqueeze(0)
    batch, m, k = a.shape
    n = b.shape[-1]
    if dot_dtype is None:
        dot_dtype = (
            a.dtype if a.dtype == b.dtype else torch.promote_types(torch.promote_types(a.dtype, b.dtype), torch.float32)
        )
    if out is None:
        out = torch.empty((m, n) if is_2d else (batch, m, n), device=a.device, dtype=out_dtype or dot_dtype)
    if batch == 0 or m == 0 or n == 0:
        return out
    c = out.unsqueeze(0) if out.ndim == 2 else out
    target = cuda_device_caps(a.device)
    native_half = a.dtype == b.dtype == dot_dtype and dot_dtype in HALF_DTYPES
    if tile is None:
        tile_dtype = dot_dtype if native_half or dot_dtype == torch.float64 else torch.float32
        tile = select_core_tile(
            CoreLaunchContext(num_rows=m, channels=n, reduction=max(k, 1), dtype=tile_dtype),
            _GENERIC,
            target=target,
            target_deltas=_TARGETS,
        )
    block_m, block_n, block_k = gemm_blocks(m, n, k, tile)
    descriptors = None
    if _SM90.matches(target) and native_half:
        descriptors = _tma_operands(a, b, c, block_m, block_n, block_k)
    lhs, rhs, dest = descriptors if descriptors is not None else (a, b, c)
    launch_program_tiles(
        _strided_bmm,
        batch * ceil_div(m, block_m) * ceil_div(n, block_n),
        lhs,
        rhs,
        dest,
        None if bias is None else resolve_neg_preserving_broadcast(bias).contiguous(),
        m,
        n,
        k,
        *a.stride(),
        *b.stride(),
        *c.stride(),
        _DOT_TYPES[dot_dtype],
        block_m,
        block_n,
        block_k,
        input_precision=supported_triton_dot_precision(precision, target) if dot_dtype == torch.float32 else "ieee",
        fp16_acc=fp16_acc and dot_dtype == torch.float16,
        accumulate=accumulate,
        use_tma=descriptors is not None,
        transpose_a=descriptors is not None and a.stride(-1) != 1,
        transpose_b=descriptors is not None and b.stride(-1) != 1,
        num_warps=tile.num_warps,
        num_stages=tile.num_stages,
    )
    return out


def gemm_blocks(m: int, n: int, k: int, tile: CoreTileConfig = _GENERIC.default) -> tuple[int, int, int]:
    assert tile.block_channels is not None and tile.block_reduction is not None
    block_m = tile.block_rows if m >= 48 else 32 if m >= 24 else 16
    block_n = tile.block_channels if n >= 48 else 32 if n >= 24 else 16
    block_k = tile.block_reduction if k >= 24 else 16
    return block_m, block_n, block_k


def _tma_operands(
    a: Tensor, b: Tensor, c: Tensor, block_m: int, block_n: int, block_k: int
) -> tuple[TensorDescriptor, TensorDescriptor, TensorDescriptor] | None:
    # Map the physically contiguous axis and transpose on load to avoid packing the matrix.
    trans_a = a.stride(-1) != 1
    trans_b = b.stride(-1) != 1
    if trans_a:
        a = a.mT
    if trans_b:
        b = b.mT
    if not (can_map_tma_matrix(a) and can_map_tma_matrix(b) and can_map_tma_matrix(c)):
        return None
    return (
        TensorDescriptor.from_tensor(a, [1, block_k, block_m] if trans_a else [1, block_m, block_k]),
        TensorDescriptor.from_tensor(b, [1, block_n, block_k] if trans_b else [1, block_k, block_n]),
        TensorDescriptor.from_tensor(c, [1, block_m, block_n]),
    )


@triton.jit
def _load_batched_tile(matrix, batch, row, column, rows: tl.constexpr, columns: tl.constexpr, transposed: tl.constexpr):
    if transposed:
        tile = matrix.load([batch, column, row])
        return tl.trans(tl.reshape(tile, (columns, rows)))
    else:
        tile = matrix.load([batch, row, column])
        return tl.reshape(tile, (rows, columns))


@triton.jit
def _strided_bmm(
    a_ptr,
    b_ptr,
    c_ptr,
    bias_ptr,
    M,
    N,
    K,
    a_stride_b,
    a_stride_m,
    a_stride_k,
    b_stride_b,
    b_stride_k,
    b_stride_n,
    c_stride_b,
    c_stride_m,
    c_stride_n,
    dot_dtype: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    input_precision: tl.constexpr,
    fp16_acc: tl.constexpr,
    accumulate: tl.constexpr,
    use_tma: tl.constexpr,
    transpose_a: tl.constexpr,
    transpose_b: tl.constexpr,
    program_start=None,
) -> None:
    tile_id = paged_program_id(program_start)
    m_tiles = tl.cdiv(tl.cast(M, tl.int64), block_m)
    n_tiles = tl.cdiv(tl.cast(N, tl.int64), block_n)
    mn_tiles = m_tiles * n_tiles
    batch = tile_id // mn_tiles
    local = tile_id - batch * mn_tiles
    m_tile = local // n_tiles
    n_tile = local - m_tile * n_tiles
    m_tile, n_tile = tl.swizzle2d(m_tile, n_tile, m_tiles, n_tiles, 8)

    m_offs = m_tile * block_m + tl.arange(0, block_m).to(tl.int64)
    n_offs = n_tile * block_n + tl.arange(0, block_n).to(tl.int64)
    m_mask = m_offs < M
    n_mask = n_offs < N

    if use_tma:
        sample = batch.to(tl.int32)
        row = (m_tile * block_m).to(tl.int32)
        column = (n_tile * block_n).to(tl.int32)
    else:
        a_batch = a_ptr + batch * a_stride_b
        b_batch = b_ptr + batch * b_stride_b
    acc_ty: tl.constexpr = tl.float16 if fp16_acc else tl.float64 if dot_dtype == tl.float64 else tl.float32
    acc = tl.zeros((block_m, block_n), dtype=acc_ty)
    k_lanes = tl.arange(0, block_k).to(tl.int64)

    for k_start in range(0, tl.cast(K, tl.int64), block_k):
        if use_tma:
            k = tl.cast(k_start, tl.int32)
            lhs = _load_batched_tile(a_ptr, sample, row, k, block_m, block_k, transpose_a)
            rhs = _load_batched_tile(b_ptr, sample, k, column, block_k, block_n, transpose_b)
        else:
            k_offs = k_start + k_lanes
            k_mask = k_offs < K
            lhs = tl.load(
                a_batch + m_offs[:, None] * a_stride_m + k_offs[None, :] * a_stride_k,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(dot_dtype)
            rhs = tl.load(
                b_batch + k_offs[:, None] * b_stride_k + n_offs[None, :] * b_stride_n,
                mask=k_mask[:, None] & n_mask[None, :],
                other=0.0,
            ).to(dot_dtype)
        if input_precision == "tf32":
            lhs = round_tf32(lhs)
            rhs = round_tf32(rhs)
        if dot_dtype == tl.float64:
            acc += tl.dot(lhs, rhs, input_precision="ieee", out_dtype=tl.float64)
        else:
            acc = tl.dot(lhs, rhs, acc, input_precision=input_precision, out_dtype=acc_ty)

    if bias_ptr is not None:
        bias = tl.load(bias_ptr + n_offs, mask=n_mask, other=0.0).to(acc_ty)
        acc += bias[None, :]

    if not use_tma:
        c_offs = c_ptr + batch * c_stride_b + m_offs[:, None] * c_stride_m + n_offs[None, :] * c_stride_n
        out_mask = m_mask[:, None] & n_mask[None, :]
    if accumulate:
        if use_tma:
            previous = c_ptr.load([sample, row, column]).reshape(block_m, block_n)
        else:
            previous = tl.load(c_offs, mask=out_mask, other=0.0)
        # Keep the running FP32 total across independently reduced FP16 panels.
        if fp16_acc and previous.dtype == tl.float32:
            acc = acc.to(tl.float32)
        acc += previous.to(acc.dtype)
    if use_tma:
        c_ptr.store([sample, row, column], acc.to(c_ptr.dtype).reshape(1, block_m, block_n))
    else:
        tl.store(c_offs, acc, mask=out_mask)
