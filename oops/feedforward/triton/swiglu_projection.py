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

from oops.core.triton import negate_float_bits, round_tf32
from oops.runtime import CUDA_MAX_GRID_X, supported_triton_dot_precision
from oops.runtime.cuda import cuda_device_caps

from .schedule import DenseFFNConfig

_MAX_PERSISTENT_PROGRAMS = 65535


def project_swiglu(
    affine: Tensor,
    gate_weight: Tensor,
    up_weight: Tensor,
    upstream: Tensor | None,
    hidden: int,
    need_activation: bool,
    need_gate: bool = False,
    need_up: bool = False,
    *,
    config: DenseFFNConfig,
    input_precision: str,
    fp16_accum: bool = False,
    activation_out: Tensor | None = None,
) -> tuple[Tensor | None, Tensor | None]:
    r"""Fused dense gate+up GEMM and FP32 SwiGLU forward or backward recompute."""
    resolved_precision = supported_triton_dot_precision(input_precision, cuda_device_caps(affine.device))
    use_fp16_accum = fp16_accum and affine.dtype is torch.float16
    rows, channels = affine.shape
    grad_columns = (int(need_gate) + int(need_up)) * hidden
    projections = torch.empty((rows, grad_columns), device=affine.device, dtype=affine.dtype) if grad_columns else None
    if need_activation:
        activation = (
            torch.empty((rows, hidden), device=affine.device, dtype=affine.dtype)
            if activation_out is None
            else activation_out
        )
    else:
        activation = None

    if rows == 0 or hidden == 0:
        if activation is not None and hidden > 0:
            pass
        return projections, activation

    block_m, block_n, block_k = config.block_m, config.block_n, config.block_k
    tiles = triton.cdiv(rows, block_m) * triton.cdiv(hidden, block_n)
    grid = min(tiles, _MAX_PERSISTENT_PROGRAMS)
    _project_swiglu[(grid,)](
        affine,
        gate_weight,
        up_weight,
        upstream if upstream is not None else affine,
        projections if projections is not None else affine,
        activation if activation is not None else affine,
        rows,
        channels,
        hidden,
        affine.stride(0),
        affine.stride(1),
        gate_weight.stride(0),
        gate_weight.stride(1),
        up_weight.stride(0),
        up_weight.stride(1),
        upstream.stride(0) if upstream is not None else 0,
        upstream.stride(1) if upstream is not None else 0,
        activation.stride(0) if activation is not None else 0,
        NEED_ACTIVATION=need_activation,
        NEED_GRAD_GATE=need_gate,
        NEED_GRAD_UP=need_up,
        HAS_UPSTREAM=upstream is not None,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        GROUP_M=config.group_m,
        PAIRED_DOT=config.paired_dot,
        SINGLE_TILE=tiles <= _MAX_PERSISTENT_PROGRAMS,
        INPUT_PRECISION=resolved_precision,
        FP16_ACCUM=use_fp16_accum,
        NEGATIVE_AFFINE=affine.is_neg(),
        NEGATIVE_GATE=gate_weight.is_neg(),
        NEGATIVE_UP=up_weight.is_neg(),
        NEGATIVE_UPSTREAM=upstream.is_neg() if upstream is not None else False,
        num_warps=config.num_warps,
        num_stages=config.num_stages,
        enable_fp_fusion=False,
    )
    return projections, activation


def dense_mm(
    left: Tensor,
    right: Tensor,
    *,
    config: DenseFFNConfig,
    input_precision: str,
    fp16_accum: bool = False,
    out: Tensor | None = None,
    right_tail: Tensor | None = None,
    output_dtype: torch.dtype | None = None,
) -> Tensor:
    r"""Contract ``(M, K) @ (K, N)`` in pure Triton, optionally pairing a tail ``(K/2, N)``."""
    rows, contraction = left.shape
    outputs = right.shape[1]
    dtype = output_dtype or left.dtype
    destination = torch.empty((rows, outputs), device=left.device, dtype=dtype) if out is None else out
    if rows == 0 or outputs == 0:
        return destination
    if contraction == 0:
        return destination.zero_()

    resolved_precision = supported_triton_dot_precision(input_precision, cuda_device_caps(left.device))
    use_fp16_accum = fp16_accum and left.dtype is torch.float16
    block_m, block_n, block_k = config.block_m, config.block_n, config.block_k
    tiles = triton.cdiv(rows, block_m) * triton.cdiv(outputs, block_n)
    grid = min(tiles, CUDA_MAX_GRID_X)
    paired = right_tail is not None
    _dense_mm[(grid,)](
        left,
        right,
        right_tail if right_tail is not None else right,
        destination,
        rows,
        outputs,
        contraction,
        left.stride(0),
        left.stride(1),
        right.stride(0),
        right.stride(1),
        right_tail.stride(0) if right_tail is not None else 0,
        right_tail.stride(1) if right_tail is not None else 0,
        destination.stride(0),
        destination.stride(1),
        tiles,
        GRID_STRIDE=grid < tiles,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        GROUP_M=config.group_m,
        PAIRED_WEIGHT=paired,
        INPUT_PRECISION=resolved_precision,
        FP16_ACCUM=use_fp16_accum,
        NEGATIVE_LEFT=left.is_neg(),
        NEGATIVE_RIGHT=right.is_neg(),
        NEGATIVE_TAIL=right_tail.is_neg() if right_tail is not None else False,
        num_warps=config.num_warps,
        num_stages=config.num_stages,
    )
    return destination


@triton.jit
def swiglu_terms(
    gate,
    up,
    upstream,
    NEED_ACTIVATION: tl.constexpr,
    NEED_GATE: tl.constexpr,
    NEED_UP: tl.constexpr,
):
    r"""Return the activation and requested projection adjoints before storage casts."""
    sigmoid = tl.sigmoid(gate)
    value = gate * sigmoid
    activation = value * up if NEED_ACTIVATION else value
    du = upstream * value if NEED_UP else value
    dg = value
    if NEED_GATE:
        product = upstream * up
        derivative = sigmoid * (1.0 + gate * (1.0 - sigmoid))
        dg = product * derivative
    return activation, dg, du


@triton.jit
def _swizzled_tile(tile, tiles_m, tiles_n, GROUP_M: tl.constexpr):
    group_tiles = GROUP_M * tiles_n
    group_id = tile // group_tiles
    first_m = group_id * GROUP_M
    group_size_m = tl.minimum(tiles_m - first_m, GROUP_M)
    in_group = tile % group_tiles
    tile_m = first_m + (in_group % group_size_m)
    tile_n = in_group // group_size_m
    return tile_m, tile_n


@triton.jit(do_not_specialize=["M"])
def _project_swiglu(
    affine_ptr,
    gate_ptr,
    up_ptr,
    upstream_ptr,
    projection_ptr,
    activation_ptr,
    M,
    K: tl.constexpr,
    H: tl.constexpr,
    affine_row_stride,
    affine_channel_stride,
    gate_row_stride,
    gate_channel_stride,
    up_row_stride,
    up_channel_stride,
    upstream_row_stride,
    upstream_col_stride,
    activation_row_stride,
    NEED_ACTIVATION: tl.constexpr,
    NEED_GRAD_GATE: tl.constexpr,
    NEED_GRAD_UP: tl.constexpr,
    HAS_UPSTREAM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    PAIRED_DOT: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    FP16_ACCUM: tl.constexpr,
    NEGATIVE_AFFINE: tl.constexpr,
    NEGATIVE_GATE: tl.constexpr,
    NEGATIVE_UP: tl.constexpr,
    NEGATIVE_UPSTREAM: tl.constexpr,
) -> None:
    tiles_m = tl.cdiv(tl.cast(M, tl.int64), BLOCK_M)
    tiles_n: tl.constexpr = triton.cdiv(H, BLOCK_N)
    tile_count = tiles_m * tiles_n
    program = tl.program_id(0).to(tl.int64)
    acc_dtype: tl.constexpr = tl.float16 if FP16_ACCUM else tl.float32
    needs_up: tl.constexpr = NEED_ACTIVATION or NEED_GRAD_GATE
    steps = 1 if SINGLE_TILE else tl.cdiv(tile_count - program, tl.num_programs(0))
    for step in range(steps):
        tile = program if SINGLE_TILE else program + tl.cast(step, tl.int64) * tl.num_programs(0)
        tile_m, tile_n = _swizzled_tile(tile, tiles_m, tiles_n, GROUP_M)
        rows = tile_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        columns = tile_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        keys = tl.arange(0, BLOCK_K).to(tl.int64)
        if PAIRED_DOT and needs_up:
            acc = tl.zeros((BLOCK_M, 2 * BLOCK_N), acc_dtype)
        else:
            gate_acc = tl.zeros((BLOCK_M, BLOCK_N), acc_dtype)
            if needs_up:
                up_acc = tl.zeros((BLOCK_M, BLOCK_N), acc_dtype)

        for offset in range(triton.cdiv(K, BLOCK_K)):
            kk = tl.cast(offset, tl.int64) * BLOCK_K + keys
            affine_mask = (rows[:, None] < M) & (kk[None, :] < K)
            affine = tl.load(
                affine_ptr + rows[:, None] * affine_row_stride + kk[None, :] * affine_channel_stride,
                mask=affine_mask,
                other=0.0,
            )
            if NEGATIVE_AFFINE:
                affine = tl.where(affine_mask, negate_float_bits(affine), affine)
            weight_mask = (kk[:, None] < K) & (columns[None, :] < H)
            gate_w = tl.load(
                gate_ptr + columns[None, :] * gate_row_stride + kk[:, None] * gate_channel_stride,
                mask=weight_mask,
                other=0.0,
            )
            if NEGATIVE_GATE:
                gate_w = tl.where(weight_mask, negate_float_bits(gate_w), gate_w)
            if INPUT_PRECISION == "tf32":
                affine = round_tf32(affine)
                gate_w = round_tf32(gate_w)
            if needs_up:
                up_w = tl.load(
                    up_ptr + columns[None, :] * up_row_stride + kk[:, None] * up_channel_stride,
                    mask=weight_mask,
                    other=0.0,
                )
                if NEGATIVE_UP:
                    up_w = tl.where(weight_mask, negate_float_bits(up_w), up_w)
                if INPUT_PRECISION == "tf32":
                    up_w = round_tf32(up_w)
                if PAIRED_DOT:
                    joined = tl.reshape(tl.join(gate_w, up_w), (BLOCK_K, 2 * BLOCK_N))
                    acc = tl.dot(affine, joined, acc, input_precision=INPUT_PRECISION, out_dtype=acc_dtype)
                else:
                    gate_acc = tl.dot(affine, gate_w, gate_acc, input_precision=INPUT_PRECISION, out_dtype=acc_dtype)
                    up_acc = tl.dot(affine, up_w, up_acc, input_precision=INPUT_PRECISION, out_dtype=acc_dtype)
            else:
                gate_acc = tl.dot(affine, gate_w, gate_acc, input_precision=INPUT_PRECISION, out_dtype=acc_dtype)

        if PAIRED_DOT and needs_up:
            gate_acc, up_acc = tl.split(tl.reshape(acc, (BLOCK_M, BLOCK_N, 2)))

        # Round projections to the prepared operand dtype before the FP32 SwiGLU.
        gate = gate_acc.to(affine_ptr.dtype.element_ty).to(tl.float32)
        up = up_acc.to(affine_ptr.dtype.element_ty).to(tl.float32) if needs_up else gate
        active = (rows[:, None] < M) & (columns[None, :] < H)
        if HAS_UPSTREAM and (NEED_GRAD_GATE or NEED_GRAD_UP):
            upstream_val = tl.load(
                upstream_ptr + rows[:, None] * upstream_row_stride + columns[None, :] * upstream_col_stride,
                mask=active,
                other=0.0,
            )
            if NEGATIVE_UPSTREAM:
                upstream_val = tl.where(active, negate_float_bits(upstream_val), upstream_val)
            upstream_f32 = upstream_val.to(tl.float32)
        else:
            upstream_f32 = gate

        activation, grad_gate, grad_up = swiglu_terms(
            gate, up, upstream_f32, NEED_ACTIVATION, NEED_GRAD_GATE, NEED_GRAD_UP
        )
        if NEED_GRAD_GATE or NEED_GRAD_UP:
            grad_stride: tl.constexpr = 2 * H if (NEED_GRAD_GATE and NEED_GRAD_UP) else H
            proj_offset = rows[:, None] * grad_stride + columns[None, :]
            if NEED_GRAD_GATE:
                tl.store(projection_ptr + proj_offset, grad_gate.to(projection_ptr.dtype.element_ty), mask=active)
            if NEED_GRAD_UP:
                up_col_offset: tl.constexpr = H if NEED_GRAD_GATE else 0
                tl.store(
                    projection_ptr + proj_offset + up_col_offset,
                    grad_up.to(projection_ptr.dtype.element_ty),
                    mask=active,
                )
        if NEED_ACTIVATION:
            tl.store(
                activation_ptr + rows[:, None] * activation_row_stride + columns[None, :],
                activation.to(activation_ptr.dtype.element_ty),
                mask=active,
            )


@triton.jit(do_not_specialize=["M", "tile_count"])
def _dense_mm(
    left_ptr,
    right_ptr,
    tail_ptr,
    out_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    left_row_stride,
    left_col_stride,
    right_row_stride,
    right_col_stride,
    tail_row_stride,
    tail_col_stride,
    out_row_stride,
    out_col_stride,
    tile_count,
    GRID_STRIDE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    PAIRED_WEIGHT: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    FP16_ACCUM: tl.constexpr,
    NEGATIVE_LEFT: tl.constexpr,
    NEGATIVE_RIGHT: tl.constexpr,
    NEGATIVE_TAIL: tl.constexpr,
) -> None:
    tile_dtype: tl.constexpr = tl.int64 if GRID_STRIDE else tl.int32
    first = tl.program_id(0).to(tile_dtype)
    stride = tl.num_programs(0)
    steps = tl.cdiv(tile_count - first, stride) if GRID_STRIDE else 1
    tiles_m = tl.cdiv(tl.cast(M, tl.int64), BLOCK_M)
    tiles_n: tl.constexpr = triton.cdiv(N, BLOCK_N)
    acc_dtype: tl.constexpr = tl.float16 if FP16_ACCUM else tl.float32

    for step in range(steps):
        tile = (first + tl.cast(step, tile_dtype) * stride).to(tl.int64)
        tile_m, tile_n = _swizzled_tile(tile, tiles_m, tiles_n, GROUP_M)
        rows = tile_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        cols = tile_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        keys = tl.arange(0, BLOCK_K).to(tl.int64)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=acc_dtype)

        for k_step in range(triton.cdiv(K, BLOCK_K)):
            kk = tl.cast(k_step, tl.int64) * BLOCK_K + keys
            left_mask = (rows[:, None] < M) & (kk[None, :] < K)
            left = tl.load(
                left_ptr + rows[:, None] * left_row_stride + kk[None, :] * left_col_stride,
                mask=left_mask,
                other=0.0,
            )
            if NEGATIVE_LEFT:
                left = tl.where(left_mask, negate_float_bits(left), left)

            right_addr = right_ptr + kk[:, None] * right_row_stride + cols[None, :] * right_col_stride
            if PAIRED_WEIGHT:
                half: tl.constexpr = K // 2
                in_tail = kk[:, None] >= half
                tail_addr = tail_ptr + (kk[:, None] - half) * tail_row_stride + cols[None, :] * tail_col_stride
                right_addr = tl.where(in_tail, tail_addr, right_addr)
            right_mask = (kk[:, None] < K) & (cols[None, :] < N)
            right = tl.load(right_addr, mask=right_mask, other=0.0)
            if PAIRED_WEIGHT:
                if NEGATIVE_RIGHT and NEGATIVE_TAIL:
                    right = tl.where(right_mask, negate_float_bits(right), right)
                elif NEGATIVE_RIGHT:
                    right = tl.where(right_mask & ~in_tail, negate_float_bits(right), right)
                elif NEGATIVE_TAIL:
                    right = tl.where(right_mask & in_tail, negate_float_bits(right), right)
            else:
                if NEGATIVE_RIGHT:
                    right = tl.where(right_mask, negate_float_bits(right), right)

            if INPUT_PRECISION == "tf32":
                left, right = round_tf32(left), round_tf32(right)
            acc = tl.dot(left, right, acc, input_precision=INPUT_PRECISION, out_dtype=acc_dtype)

        out_mask = (rows[:, None] < M) & (cols[None, :] < N)
        tl.store(
            out_ptr + rows[:, None] * out_row_stride + cols[None, :] * out_col_stride,
            acc.to(out_ptr.dtype.element_ty),
            mask=out_mask,
        )
