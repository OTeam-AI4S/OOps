# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from math import prod

import torch
import triton
import triton.language as tl
from torch import Tensor

from oops.core.math import ceil_div
from oops.runtime import (
    HALF_DTYPES,
    broadcast_shapes,
    cuda_device_caps,
    cuda_device_caps_if_needed,
    cuda_device_context,
    empty_contiguous,
    matmul_precision,
    supported_triton_dot_precision,
)
from oops.runtime.cuda import feature_grid, launch_program_tiles

from . import kernel
from .broadcast_generic import _aligned_batch_strides
from .profiles import ASSIGNMENT_CONTRACT_SCHEDULE
from .schedule import AssignmentContractProblem

_TORCH_TO_TL_DTYPE = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
    torch.float64: tl.float64,
}


def _select_contract_config(
    device: torch.device,
    batches: int,
    m: int,
    n: int,
    k: int,
    repeats: int,
    dtype: torch.dtype,
    padded_rows: bool,
):
    problem = AssignmentContractProblem(
        batches=max(1, batches),
        m=max(1, m),
        n=max(1, n),
        k=max(1, k),
        repeats=max(1, repeats),
        dtype=dtype,
        padded_rows=padded_rows,
    )
    target = cuda_device_caps_if_needed(device, ASSIGNMENT_CONTRACT_SCHEDULE.target_changes_config(problem))
    return ASSIGNMENT_CONTRACT_SCHEDULE.resolve(problem, target=target)


def _run_assignment_contract(
    left: Tensor,
    right: Tensor,
    *,
    transpose_left: bool = False,
    transpose_right: bool = False,
    scale: Tensor | None = None,
    scale_mode: int = 0,
    target_batch: tuple[int, ...] | None = None,
    work_dtype: torch.dtype | None = None,
    out_dtype: torch.dtype | None = None,
) -> Tensor:
    if transpose_left:
        m, k = left.shape[-1], left.shape[-2]
        a_stride_m, a_stride_k = left.stride(-1), left.stride(-2)
    else:
        m, k = left.shape[-2], left.shape[-1]
        a_stride_m, a_stride_k = left.stride(-2), left.stride(-1)

    if transpose_right:
        n = right.shape[-2]
        b_stride_k, b_stride_n = right.stride(-1), right.stride(-2)
    else:
        n = right.shape[-1]
        b_stride_k, b_stride_n = right.stride(-2), right.stride(-1)

    scale_prefix = () if scale is None or scale.ndim == 0 else tuple(scale.shape[:-1])
    logical_prefix = tuple(broadcast_shapes(left.shape[:-2], right.shape[:-2], scale_prefix))
    resolved_out_batch = logical_prefix if target_batch is None else tuple(target_batch)
    resolved_work = torch.promote_types(left.dtype, right.dtype) if work_dtype is None else work_dtype
    if resolved_work not in _TORCH_TO_TL_DTYPE:
        resolved_work = torch.float32
    resolved_out_dtype = resolved_work if out_dtype is None else out_dtype

    out_shape = (*resolved_out_batch, m, n)
    owned_batches = prod(resolved_out_batch)
    if owned_batches == 0 or m == 0 or n == 0:
        return empty_contiguous(out_shape, device=left.device, dtype=resolved_out_dtype)

    rank = len(logical_prefix)
    owned_prefix = (1,) * (rank - len(resolved_out_batch)) + resolved_out_batch
    repeat_prefix = tuple(full if own == 1 else 1 for full, own in zip(logical_prefix, owned_prefix, strict=True))
    repeats = prod(repeat_prefix)
    if k == 0 or repeats == 0:
        return torch.zeros(out_shape, device=left.device, dtype=resolved_out_dtype)

    a_batch_strides = _aligned_batch_strides(tuple(left.shape[:-2]), left.stride()[:-2], logical_prefix)
    b_batch_strides = _aligned_batch_strides(tuple(right.shape[:-2]), right.stride()[:-2], logical_prefix)
    s_batch_strides: tuple[int, ...] = ()
    s_stride = 0
    neg_s = False
    if scale is not None and scale_mode != 0:
        if scale.ndim == 0:
            s_batch_strides = (0,) * rank
            s_stride = 0
        else:
            s_batch_strides = _aligned_batch_strides(tuple(scale.shape[:-1]), scale.stride()[:-1], logical_prefix)
            s_stride = 0 if scale.shape[-1] == 1 else scale.stride(-1)
        neg_s = scale.is_neg()

    double = resolved_work is torch.float64
    padded_rows = (
        right.stride(-1) == 1
        and right.stride(-2) > right.shape[-1]
        and right.stride(-2) * right.element_size() % 16 == 0
    )
    config = _select_contract_config(left.device, owned_batches, m, n, k, repeats, resolved_work, padded_rows)
    if double:
        dot_precision = "ieee"
    elif resolved_work is torch.float32:
        dot_precision = supported_triton_dot_precision(matmul_precision(torch.float32), cuda_device_caps(left.device))
    else:
        dot_precision = "ieee"

    m_tiles = ceil_div(m, config.block_m)
    n_tiles = ceil_div(n, config.block_n)
    _, gy, gz = feature_grid(1, n_tiles)
    out = torch.empty(out_shape, device=left.device, dtype=resolved_out_dtype)
    placeholder = left

    with cuda_device_context(left.device):
        launch_program_tiles(
            kernel.assignment_contract,
            owned_batches * m_tiles,
            left,
            right,
            scale if scale is not None and scale_mode != 0 else placeholder,
            out,
            owned_batches,
            m,
            n,
            k,
            config.block_m,
            config.block_n,
            config.block_k,
            _TORCH_TO_TL_DTYPE[resolved_work],
            double,
            dot_precision,
            owned_prefix,
            repeat_prefix,
            repeats,
            a_batch_strides,
            a_stride_m,
            a_stride_k,
            b_batch_strides,
            b_stride_k,
            b_stride_n,
            SCALE_MODE=scale_mode if scale is not None else 0,
            S_BATCH_STRIDES=s_batch_strides,
            S_STRIDE=s_stride,
            NEG_A=left.is_neg(),
            NEG_B=right.is_neg(),
            NEG_S=neg_s,
            grid_tail=(gy, gz),
            num_warps=config.num_warps,
            num_stages=config.num_stages,
            **({"enable_fp_fusion": False} if scale_mode == 3 else {}),
        )
    return out


def _run_assignment_vjp_finish(
    packed: Tensor,
    atom: Tensor,
    mask: Tensor,
    extra_col: int,
    need_atom: bool,
    need_mask: bool,
) -> tuple[Tensor | None, Tensor | None]:
    logical_prefix = tuple(packed.shape[:-2])
    atoms = atom.shape[-2]
    channels = atom.shape[-1]
    rank = len(logical_prefix)
    packed_c = packed.resolve_neg().contiguous()

    dx = None
    if need_atom:
        dx = torch.empty(atom.shape, device=atom.device, dtype=atom.dtype)
        owned_elements = dx.numel()
        if owned_elements > 0:
            atom_batch = tuple(atom.shape[:-2])
            owned_prefix = (1,) * (rank - len(atom_batch)) + atom_batch
            repeat_prefix = tuple(
                full if own == 1 else 1 for full, own in zip(logical_prefix, owned_prefix, strict=True)
            )
            repeats = prod(repeat_prefix)
            p_batch_strides = packed_c.stride()[:-2]
            if mask.ndim == 0:
                m_batch_strides = (0,) * rank
                m_atom_stride = 0
            else:
                m_batch_strides = _aligned_batch_strides(tuple(mask.shape[:-1]), mask.stride()[:-1], logical_prefix)
                m_atom_stride = 0 if mask.shape[-1] == 1 else mask.stride(-1)
            with cuda_device_context(atom.device):
                launch_program_tiles(
                    kernel.assignment_vjp_finish_atom,
                    ceil_div(owned_elements, 256),
                    packed_c,
                    mask,
                    dx,
                    owned_elements,
                    atoms,
                    channels,
                    extra_col,
                    owned_prefix,
                    repeat_prefix,
                    repeats,
                    p_batch_strides,
                    m_batch_strides,
                    m_atom_stride,
                    NEG_MASK=mask.is_neg(),
                    BLOCK=256,
                    num_warps=4,
                    enable_fp_fusion=False,
                )

    dm = None
    if need_mask:
        dm = torch.empty(mask.shape, device=mask.device, dtype=mask.dtype)
        owned_elements = dm.numel()
        if owned_elements > 0:
            logical_row_shape = (*logical_prefix, atoms)
            row_rank = len(logical_row_shape)
            mask_tuple = () if mask.ndim == 0 else tuple(mask.shape)
            owned_shape = (1,) * (row_rank - len(mask_tuple)) + mask_tuple
            repeat_shape = tuple(
                full if own == 1 else 1 for full, own in zip(logical_row_shape, owned_shape, strict=True)
            )
            repeats = prod(repeat_shape)
            p_row_strides = packed_c.stride()[:-1]
            x_row_strides = _aligned_batch_strides(tuple(atom.shape[:-1]), atom.stride()[:-1], logical_row_shape)
            block_c = min(512, max(32, triton.next_power_of_2(max(1, channels))))
            with cuda_device_context(mask.device):
                launch_program_tiles(
                    kernel.assignment_vjp_finish_mask,
                    owned_elements,
                    packed_c,
                    atom,
                    dm,
                    owned_elements,
                    channels,
                    extra_col,
                    owned_shape,
                    repeat_shape,
                    repeats,
                    p_row_strides,
                    x_row_strides,
                    atom.stride(-1),
                    NEG_ATOM=atom.is_neg(),
                    BLOCK_C=block_c,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
    return dx, dm


def _feature_dtype(atom, weights, mask, work_dtype):
    # A binary mask leaves both the feature and its weight exactly
    # representable in the input dtype. The dot still accumulates into FP32.
    if atom.is_cuda and mask.dtype == torch.bool and atom.dtype == weights.dtype and atom.dtype in HALF_DTYPES:
        return atom.dtype
    return work_dtype


def _assignment_features(prefix, rows, channels, dtype, atom):
    # The final column carries the normalization weight. Align the stride
    # for vectorized reads without changing the logical contraction shape.
    width = channels + 1
    if atom.is_cuda and atom.dtype in HALF_DTYPES and dtype != torch.float64:
        alignment = 16 // dtype.itemsize
        width = ceil_div(width, alignment) * alignment
    return torch.empty((*prefix, rows, width), dtype=dtype, device=atom.device)[..., : channels + 1]


def _assignment_mean_metadata(
    atom: Tensor,
    weights: Tensor,
    mask: Tensor,
    *,
    work_dtype: torch.dtype,
    out_dtype: torch.dtype,
    symbolic: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    mask_prefix = () if mask.ndim == 0 else mask.shape[:-1]
    prefix = broadcast_shapes(atom.shape[:-2], weights.shape[:-2], mask_prefix, symbolic=symbolic)
    atoms, channels = atom.shape[-2:]
    tokens = weights.shape[-1]
    live = (
        torch.sym_min(atoms, 1) * torch.sym_min(channels, 1) * torch.sym_min(tokens, 1) * torch.sym_min(prod(prefix), 1)
    )
    storage = _feature_dtype(atom, weights, mask, work_dtype)
    return (
        torch.empty((*prefix, tokens, channels), device=atom.device, dtype=out_dtype),
        _assignment_features(prefix, live * atoms, channels, storage, atom),
        torch.empty((*prefix, live * tokens, channels + 1), device=atom.device, dtype=work_dtype),
    )


def _run_assignment_mean_forward(
    atom: Tensor,
    weights: Tensor,
    mask: Tensor,
    offset: Tensor,
    work_dtype: torch.dtype,
    out_dtype: torch.dtype,
) -> tuple[Tensor, Tensor, Tensor]:
    mask_prefix = () if mask.ndim == 0 else mask.shape[:-1]
    prefix = tuple(torch.broadcast_shapes(atom.shape[:-2], weights.shape[:-2], mask_prefix))
    atoms, channels = atom.shape[-2:]
    tokens = weights.shape[-1]
    batches = prod(prefix)
    if not (batches and atoms and tokens and channels):
        output, features, totals = _assignment_mean_metadata(
            atom, weights, mask, work_dtype=work_dtype, out_dtype=out_dtype
        )
        return output.zero_(), features, totals

    with cuda_device_context(atom.device):
        x = atom.expand(*prefix, atoms, channels)
        m = mask.expand(*prefix, atoms) if mask.ndim > 0 else mask.reshape(1).expand(*prefix, atoms)
        storage = _feature_dtype(atom, weights, mask, work_dtype)
        features = _assignment_features(prefix, atoms, channels, storage, atom)
        pitch = features.stride(-2)
        cells = batches * atoms * pitch
        offset_c = offset.resolve_neg().contiguous()
        x_strides = x.stride()
        m_strides = m.stride()
        launch_program_tiles(
            kernel.assignment_pack_features,
            ceil_div(cells, 256),
            x,
            m,
            features,
            cells,
            atoms,
            channels,
            pitch,
            prefix,
            x_strides[:-2],
            x_strides[-2],
            x_strides[-1],
            m_strides[:-1],
            m_strides[-1],
            NEG_ATOM=x.is_neg(),
            NEG_MASK=m.is_neg(),
            BLOCK=256,
            num_warps=4,
            enable_fp_fusion=False,
        )
        dot_dtype = storage
        if storage == torch.bfloat16 and "bf16_tensor_core" not in cuda_device_caps(atom.device).features:
            dot_dtype = work_dtype
        totals = _run_assignment_contract(
            weights,
            features,
            transpose_left=True,
            work_dtype=dot_dtype,
            out_dtype=work_dtype,
        )
        output = torch.empty((*prefix, tokens, channels), device=atom.device, dtype=out_dtype)
        launch_program_tiles(
            kernel.assignment_finish_mean,
            ceil_div(output.numel(), 256),
            totals,
            offset_c,
            output,
            output.numel(),
            channels,
            BLOCK=256,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return output, features, totals


def _run_assignment_mean_backward(
    upstream: Tensor,
    atom: Tensor,
    weights: Tensor,
    mask: Tensor,
    offset: Tensor,
    features: Tensor,
    totals: Tensor,
    need_atom: bool,
    need_weights: bool,
    need_mask: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    prefix = tuple(totals.shape[:-2])
    atoms, channels = atom.shape[-2:]
    tokens = weights.shape[-1]
    batches = prod(prefix)
    if not (batches and atoms and tokens and channels):
        return (
            torch.zeros_like(atom, memory_format=torch.contiguous_format) if need_atom else None,
            torch.zeros_like(weights, memory_format=torch.contiguous_format) if need_weights else None,
            torch.zeros_like(mask, memory_format=torch.contiguous_format) if need_mask else None,
        )

    work_dtype = totals.dtype
    totals_c = totals.resolve_neg().contiguous()
    offset_c = offset.resolve_neg().contiguous()
    up_expanded = upstream.expand(*prefix, tokens, channels)
    block = min(512, max(32, triton.next_power_of_2(max(1, channels))))
    signal = _assignment_features(prefix, tokens, channels, work_dtype, atom)

    with cuda_device_context(atom.device):
        up_strides = up_expanded.stride()
        launch_program_tiles(
            kernel.assignment_vjp_signal,
            batches * tokens,
            totals_c,
            up_expanded,
            offset_c,
            signal,
            batches * tokens,
            tokens,
            channels,
            signal.stride(-2),
            prefix,
            up_strides[:-2],
            up_strides[-2],
            up_strides[-1],
            NEG_UPSTREAM=up_expanded.is_neg(),
            BLOCK=block,
            num_warps=4,
            enable_fp_fusion=False,
        )
        dw = (
            _run_assignment_contract(
                features,
                signal,
                transpose_right=True,
                target_batch=tuple(weights.shape[:-2]),
                work_dtype=work_dtype,
                out_dtype=weights.dtype,
            )
            if need_weights
            else None
        )
        if not (need_atom or need_mask):
            return None, dw, None

        if not need_mask:
            # Only the mask VJP consumes the count column. Scale each atom
            # projection before reducing broadcast batches and casting to dx.
            grad_atom = _run_assignment_contract(
                weights,
                signal[..., :channels],
                scale=mask,
                scale_mode=3,
                target_batch=tuple(atom.shape[:-2]),
                work_dtype=work_dtype,
                out_dtype=atom.dtype,
            )
            return grad_atom, dw, None

        packed = _run_assignment_contract(
            weights,
            signal,
            work_dtype=work_dtype,
            out_dtype=work_dtype,
        )
        dx, dm = _run_assignment_vjp_finish(
            packed,
            atom,
            mask,
            extra_col=1,
            need_atom=need_atom,
            need_mask=need_mask,
        )
    return dx, dw, dm
