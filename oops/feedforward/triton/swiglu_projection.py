# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.tools.tensor_descriptor import TensorDescriptor

from oops.core import TargetSelector
from oops.core.triton import negate_float_bits, round_tf32
from oops.runtime import CUDA_MAX_GRID_X, HALF_DTYPES, supported_triton_dot_precision
from oops.runtime.cuda import can_map_tma_matrix, cuda_device_caps

from .schedule import DenseFFNConfig

_MAX_PERSISTENT_PROGRAMS = 65535
_SM80 = TargetSelector(backend="cuda", architectures=("sm80",))
_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))


def projection_rows_aligned(*matrices: Tensor) -> bool:
    r"""Check the vector-load requirements of SM80's interleaved projection tiles."""
    if not _SM80.matches(cuda_device_caps(matrices[0].device)):
        return True
    return all(x.stride(1) == 1 and x.stride(0) % 16 == 0 and x.data_ptr() % 16 == 0 for x in matrices)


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
    projection_out: Tensor | None = None,
) -> tuple[Tensor | None, Tensor | None]:
    r"""Fused dense gate+up GEMM and FP32 SwiGLU forward or backward recompute."""
    target = cuda_device_caps(affine.device)
    resolved_precision = supported_triton_dot_precision(input_precision, target)
    use_fp16_accum = fp16_accum and affine.dtype is torch.float16
    rows, channels = affine.shape
    grad_columns = (int(need_gate) + int(need_up)) * hidden
    projections = projection_out
    if projections is None and grad_columns:
        projections = torch.empty((rows, grad_columns), device=affine.device, dtype=affine.dtype)
    if need_activation:
        activation = (
            torch.empty((rows, hidden), device=affine.device, dtype=affine.dtype)
            if activation_out is None
            else activation_out
        )
    else:
        activation = None

    if rows == 0 or hidden == 0:
        return projections, activation

    block_m, block_n, block_k = config.block_m, config.block_n, config.block_k
    tiles = triton.cdiv(rows, block_m) * triton.cdiv(hidden, block_n)
    grid = min(tiles, _MAX_PERSISTENT_PROGRAMS)
    use_tma = (
        _SM90.matches(target)
        and affine.dtype in HALF_DTYPES
        and channels % 8 == 0
        and gate_weight.dtype == up_weight.dtype == affine.dtype
        and can_map_tma_matrix(affine)
        and can_map_tma_matrix(gate_weight)
        and can_map_tma_matrix(up_weight)
    )
    common_axis = gate_weight.stride(1) == up_weight.stride(1) == 1 or gate_weight.stride(0) == up_weight.stride(0) == 1
    _project_swiglu[(grid,)](
        TensorDescriptor.from_tensor(affine, [block_m, block_k]) if use_tma else affine,
        TensorDescriptor.from_tensor(gate_weight, [block_n, block_k]) if use_tma else gate_weight,
        TensorDescriptor.from_tensor(up_weight, [block_n, block_k]) if use_tma else up_weight,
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
        USE_TMA=use_tma,
        INTERLEAVED=_SM80.matches(target),
        COMMON_AXIS=common_axis,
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

    target = cuda_device_caps(left.device)
    resolved_precision = supported_triton_dot_precision(input_precision, target)
    use_fp16_accum = fp16_accum and left.dtype is torch.float16
    block_m, block_n, block_k = config.block_m, config.block_n, config.block_k
    tiles = triton.cdiv(rows, block_m) * triton.cdiv(outputs, block_n)
    grid = min(tiles, CUDA_MAX_GRID_X)
    paired = right_tail is not None
    hopper = _SM90.matches(target) and left.dtype in HALF_DTYPES and right.dtype == left.dtype
    transposed = hopper and right.stride(0) == 1
    right_layout = right.mT if transposed else right
    tail_layout = right_tail.mT if transposed and right_tail is not None else right_tail
    use_tma = (
        hopper
        and can_map_tma_matrix(left)
        and can_map_tma_matrix(right_layout)
        and (
            tail_layout is None
            or (
                contraction % (2 * block_k) == 0 and tail_layout.dtype == left.dtype and can_map_tma_matrix(tail_layout)
            )
        )
    )
    right_block = [block_n, block_k] if transposed else [block_k, block_n]
    tail: Tensor | TensorDescriptor = right_tail if right_tail is not None else right
    if use_tma and tail_layout is not None:
        tail = TensorDescriptor.from_tensor(tail_layout, right_block)
    _dense_mm[(grid,)](
        TensorDescriptor.from_tensor(left, [block_m, block_k]) if use_tma else left,
        TensorDescriptor.from_tensor(right_layout, right_block) if use_tma else right,
        tail,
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
        USE_TMA=use_tma,
        TRANSPOSED=use_tma and transposed,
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
    USE_TMA: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    COMMON_AXIS: tl.constexpr,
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
    paired_dot: tl.constexpr = needs_up and INTERLEAVED
    # Consecutive columns keep vector loads intact for transposed weights.
    group: tl.constexpr = 16
    steps = 1 if SINGLE_TILE else tl.cdiv(tile_count - program, tl.num_programs(0))
    for step in range(steps):
        tile = program if SINGLE_TILE else program + tl.cast(step, tl.int64) * tl.num_programs(0)
        tile_m, tile_n = _swizzled_tile(tile, tiles_m, tiles_n, GROUP_M)
        rows = tile_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        columns = tile_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        keys = tl.arange(0, BLOCK_K).to(tl.int64)
        if paired_dot:
            acc = tl.zeros((BLOCK_M, 2 * BLOCK_N), acc_dtype)
        else:
            gate_acc = tl.zeros((BLOCK_M, BLOCK_N), acc_dtype)
            if needs_up:
                up_acc = tl.zeros((BLOCK_M, BLOCK_N), acc_dtype)

        for offset in range(triton.cdiv(K, BLOCK_K)):
            if USE_TMA:
                k = tl.cast(offset * BLOCK_K, tl.int32)
                column = (tile_n * BLOCK_N).to(tl.int32)
                affine = affine_ptr.load([(tile_m * BLOCK_M).to(tl.int32), k])
                gate_w = tl.trans(gate_ptr.load([column, k]))
            else:
                kk = tl.cast(offset, tl.int64) * BLOCK_K + keys
                affine_mask = (rows[:, None] < M) & (kk[None, :] < K)
                affine = tl.load(
                    affine_ptr + rows[:, None] * affine_row_stride + kk[None, :] * affine_channel_stride,
                    mask=affine_mask,
                    other=0.0,
                )
                if NEGATIVE_AFFINE:
                    affine = tl.where(affine_mask, negate_float_bits(affine), affine)
                if paired_dot and COMMON_AXIS:
                    lanes = tl.arange(0, 2 * BLOCK_N).to(tl.int64)
                    channels = tile_n * BLOCK_N + (lanes // (2 * group)) * group + lanes % group
                    from_up = (lanes // group) % 2 != 0
                    gate_addr = gate_ptr + channels[None, :] * gate_row_stride + kk[:, None] * gate_channel_stride
                    up_addr = up_ptr + channels[None, :] * up_row_stride + kk[:, None] * up_channel_stride
                    address = tl.where(from_up[None, :], up_addr, gate_addr)
                    weight_mask = (kk[:, None] < K) & (channels[None, :] < H)
                    gate_w = tl.load(address, mask=weight_mask, other=0.0)
                    if NEGATIVE_GATE or NEGATIVE_UP:
                        negative = tl.where(from_up, NEGATIVE_UP, NEGATIVE_GATE)
                        gate_w = tl.where(weight_mask & negative[None, :], negate_float_bits(gate_w), gate_w)
                else:
                    weight_mask = (kk[:, None] < K) & (columns[None, :] < H)
                    gate_w = tl.load(
                        gate_ptr + columns[None, :] * gate_row_stride + kk[:, None] * gate_channel_stride,
                        mask=weight_mask,
                        other=0.0,
                    )
                    if NEGATIVE_GATE:
                        gate_w = tl.where(weight_mask, negate_float_bits(gate_w), gate_w)
                    if needs_up:
                        # Read each weight along its own contiguous axis before interleaving.
                        up_w = tl.load(
                            up_ptr + columns[None, :] * up_row_stride + kk[:, None] * up_channel_stride,
                            mask=weight_mask,
                            other=0.0,
                        )
                        if NEGATIVE_UP:
                            up_w = tl.where(weight_mask, negate_float_bits(up_w), up_w)
                        if paired_dot:
                            pairs = tl.reshape(tl.join(gate_w, up_w), (BLOCK_K, BLOCK_N // group, group, 2))
                            gate_w = tl.reshape(tl.permute(pairs, (0, 1, 3, 2)), (BLOCK_K, 2 * BLOCK_N))
            if INPUT_PRECISION == "tf32":
                affine = round_tf32(affine)
                gate_w = round_tf32(gate_w)
            if paired_dot:
                acc = tl.dot(affine, gate_w, acc, input_precision=INPUT_PRECISION, out_dtype=acc_dtype)
            elif needs_up:
                if USE_TMA:
                    up_w = tl.trans(up_ptr.load([column, k]))
                if INPUT_PRECISION == "tf32":
                    up_w = round_tf32(up_w)
                gate_acc = tl.dot(affine, gate_w, gate_acc, input_precision=INPUT_PRECISION, out_dtype=acc_dtype)
                up_acc = tl.dot(affine, up_w, up_acc, input_precision=INPUT_PRECISION, out_dtype=acc_dtype)
            else:
                gate_acc = tl.dot(affine, gate_w, gate_acc, input_precision=INPUT_PRECISION, out_dtype=acc_dtype)

        if paired_dot:
            groups = tl.reshape(acc, (BLOCK_M, BLOCK_N // group, 2, group))
            gates, ups = tl.split(tl.permute(groups, (0, 1, 3, 2)))
            gate_acc = tl.reshape(gates, (BLOCK_M, BLOCK_N))
            up_acc = tl.reshape(ups, (BLOCK_M, BLOCK_N))

        # Round the projections before splitting, keeping the inactive half in the operand dtype.
        operand_dtype: tl.constexpr = affine_ptr.dtype if USE_TMA else affine_ptr.dtype.element_ty
        gate_acc = gate_acc.to(operand_dtype)
        if needs_up:
            up_acc = up_acc.to(operand_dtype)
        grad_stride: tl.constexpr = 2 * H if (NEED_GRAD_GATE and NEED_GRAD_UP) else H
        up_col_offset: tl.constexpr = H if NEED_GRAD_GATE else 0
        split_rows: tl.constexpr = HAS_UPSTREAM
        if split_rows:
            gate_lo, gate_hi = tl.split(tl.trans(tl.reshape(gate_acc, (2, BLOCK_M // 2, BLOCK_N)), 1, 2, 0))
            if needs_up:
                up_lo, up_hi = tl.split(tl.trans(tl.reshape(up_acc, (2, BLOCK_M // 2, BLOCK_N)), 1, 2, 0))
        for part in tl.static_range(2 if split_rows else 1):
            if split_rows:
                part_rows = tile_m * BLOCK_M + part * (BLOCK_M // 2) + tl.arange(0, BLOCK_M // 2).to(tl.int64)
                gate_part = gate_lo if part == 0 else gate_hi
                if needs_up:
                    up_part = up_lo if part == 0 else up_hi
            else:
                part_rows = rows
                gate_part = gate_acc
                if needs_up:
                    up_part = up_acc
            gate = gate_part.to(tl.float32)
            up = up_part.to(tl.float32) if needs_up else gate
            active = (part_rows[:, None] < M) & (columns[None, :] < H)
            if HAS_UPSTREAM and (NEED_GRAD_GATE or NEED_GRAD_UP):
                upstream_val = tl.load(
                    upstream_ptr + part_rows[:, None] * upstream_row_stride + columns[None, :] * upstream_col_stride,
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
                proj_offset = part_rows[:, None] * grad_stride + columns[None, :]
                if NEED_GRAD_GATE:
                    tl.store(projection_ptr + proj_offset, grad_gate.to(projection_ptr.dtype.element_ty), mask=active)
                if NEED_GRAD_UP:
                    tl.store(
                        projection_ptr + proj_offset + up_col_offset,
                        grad_up.to(projection_ptr.dtype.element_ty),
                        mask=active,
                    )
            if NEED_ACTIVATION:
                tl.store(
                    activation_ptr + part_rows[:, None] * activation_row_stride + columns[None, :],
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
    USE_TMA: tl.constexpr,
    TRANSPOSED: tl.constexpr,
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

        if USE_TMA:
            # Keep the two dX banks in order with a uniform descriptor for each K loop.
            banks: tl.constexpr = 2 if PAIRED_WEIGHT else 1
            width: tl.constexpr = K // banks
            row = (tile_m * BLOCK_M).to(tl.int32)
            col = (tile_n * BLOCK_N).to(tl.int32)
            for bank in tl.static_range(banks):
                for k_step in range(triton.cdiv(width, BLOCK_K)):
                    k = k_step * BLOCK_K
                    left = left_ptr.load([row, bank * width + k])
                    if TRANSPOSED:
                        right = right_ptr.load([col, k]).T if bank == 0 else tail_ptr.load([col, k]).T
                    else:
                        right = right_ptr.load([k, col]) if bank == 0 else tail_ptr.load([k, col])
                    acc = tl.dot(left, right, acc, input_precision=INPUT_PRECISION, out_dtype=acc_dtype)
        else:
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
