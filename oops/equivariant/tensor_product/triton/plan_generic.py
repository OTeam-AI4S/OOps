# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
from torch import Tensor

from oops.runtime import (
    cuda_device_caps,
    cuda_device_context,
    require_native_matmul_precision_state,
    require_triton_dot_precision,
)
from oops.runtime.operands import _kernel_operand

from . import plan_kernel
from .coupling_schedule import _adjoint_block_size, _bucket_coupling_dim
from .plan_schedule import TensorProductPlanLaunch, TensorProductPlanProblem
from .profiles import resolve_plan_schedule

MODE_TO_CODE = {
    "uuu": 0,
    "uvu": 1,
    "uvv": 2,
    "uvuv": 3,
    "uuw": 4,
    "uvw": 5,
}


def _require_plan_precision(dtype: torch.dtype, input_precision: str, native_matmul_state: int) -> None:
    if dtype == torch.float64:
        return
    require_native_matmul_precision_state("TensorProductPlan", native_matmul_state)
    require_triton_dot_precision("TensorProductPlan", dtype, None, input_precision)


def _resolve_plan(
    batches: int,
    num_tiles: int,
    max_dim: int,
    has_dense_mode: bool,
    shared_weights: bool,
    input_precision: str,
    device: torch.device,
) -> TensorProductPlanLaunch:
    target = cuda_device_caps(device)
    schedule = resolve_plan_schedule(target)
    problem = TensorProductPlanProblem(
        batches=batches,
        num_tiles=num_tiles,
        max_dim=max_dim,
        has_dense_mode=has_dense_mode,
        shared_weights=shared_weights,
    )
    return schedule.resolve(problem, input_precision)


def _run_forward(
    left: Tensor,
    right: Tensor,
    weights: Tensor | None,
    payload_words: Tensor,
    offsets: tuple[int, int, int, int, int, int],
    num_forward_tiles: int,
    output_total_dim: int,
    single_mode: int,
    has_dense_mode: bool,
    block_channels: int,
    max_output_dim: int,
    input_precision: str,
    native_matmul_state: int,
    *,
    verify_precision: bool = True,
) -> Tensor:
    with cuda_device_context(left.device):
        if verify_precision and has_dense_mode and weights is not None:
            _require_plan_precision(left.dtype, input_precision, native_matmul_state)

        batches = left.shape[0]
        if batches == 0 or output_total_dim == 0 or num_forward_tiles == 0:
            return left.new_zeros((batches, output_total_dim))

        double = left.dtype == torch.float64
        coeff_dtype = torch.float64 if double else torch.float32
        output = left.new_empty((batches, output_total_dim))
        offset_0, offset_1, offset_2, _offset_3, offset_4, offset_5 = offsets
        forward_tiles = payload_words[offset_0:offset_1]
        forward_paths = payload_words[offset_1:offset_2]
        packed_coefficients = payload_words[offset_4:offset_5].view(coeff_dtype)

        plan = _resolve_plan(
            batches=batches,
            num_tiles=num_forward_tiles,
            max_dim=max(1, max_output_dim),
            has_dense_mode=has_dense_mode,
            shared_weights=False,
            input_precision=input_precision,
            device=left.device,
        )
        weights_operand = weights if weights is not None else left
        weights_batch_stride, weights_col_stride = weights.stride() if weights is not None else (0, 0)
        block_output_dim = _bucket_coupling_dim(max_output_dim)

        plan_kernel._plan_forward[plan.grid](
            left,
            right,
            weights_operand,
            forward_tiles,
            forward_paths,
            packed_coefficients,
            output,
            batches,
            num_forward_tiles,
            *left.stride(),
            *right.stride(),
            weights_batch_stride,
            weights_col_stride,
            output.stride(0),
            DOUBLE=double,
            NEGATE_LEFT=left.is_neg(),
            NEGATE_RIGHT=right.is_neg(),
            NEGATE_WEIGHTS=(weights is not None and weights.is_neg()),
            SINGLE_MODE=single_mode,
            HAS_DENSE_MODE=has_dense_mode,
            INPUT_PRECISION=plan.input_precision,
            BLOCK_CHANNELS=block_channels,
            BLOCK_PAIRS=plan.config.block_pairs,
            BLOCK_OUTPUT_DIM=block_output_dim,
            num_warps=plan.config.num_warps,
        )
        return output


def _run_backward(
    upstream: Tensor,
    left: Tensor,
    right: Tensor,
    weights: Tensor | None,
    payload_words64: Tensor,
    offsets: tuple[int, int, int, int, int, int],
    num_backward_tiles: int,
    left_total_dim: int,
    right_total_dim: int,
    weight_numel: int,
    has_zero_weighted_slice: bool,
    single_mode: int,
    has_dense_mode: bool,
    block_left_channels: int,
    max_left_dim: int,
    max_right_dim: int,
    max_output_dim: int,
    input_precision: str,
    native_matmul_state: int,
    *,
    reduce_batch: tuple[bool, bool, bool],
    need_left: bool,
    need_right: bool,
    need_weights: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    with cuda_device_context(left.device):
        if has_dense_mode and weights is not None:
            _require_plan_precision(left.dtype, input_precision, native_matmul_state)
        if not (need_left or need_right or need_weights):
            return None, None, None

        batches = left.shape[0]
        dtype = left.dtype
        double = dtype == torch.float64
        work_dtype = torch.float64 if double else torch.float32
        device = left.device

        left_broadcast, right_broadcast, weights_broadcast = reduce_batch

        if batches == 0 or num_backward_tiles == 0:
            grad_left = (
                torch.zeros((1 if left_broadcast else batches, left_total_dim), dtype=dtype, device=device)
                if need_left
                else None
            )
            grad_right = (
                torch.zeros((1 if right_broadcast else batches, right_total_dim), dtype=dtype, device=device)
                if need_right
                else None
            )
            grad_weights = (
                torch.zeros((1 if weights_broadcast else batches, weight_numel), dtype=dtype, device=device)
                if (need_weights and weights is not None)
                else None
            )
            return grad_left, grad_right, grad_weights

        if need_left:
            left_rows = 1 if left_broadcast else batches
            grad_left_dtype = work_dtype if (left_broadcast and dtype != work_dtype) else dtype
            grad_left_buffer = (
                torch.zeros((left_rows, left_total_dim), dtype=grad_left_dtype, device=device)
                if left_broadcast
                else torch.empty((left_rows, left_total_dim), dtype=grad_left_dtype, device=device)
            )
            grad_left_batch_stride = 0 if left_broadcast else grad_left_buffer.stride(0)
        else:
            grad_left_buffer = left
            grad_left_batch_stride = 0
            grad_left_dtype = dtype

        if need_right:
            right_rows = 1 if right_broadcast else batches
            grad_right_buffer = torch.zeros((right_rows, right_total_dim), dtype=work_dtype, device=device)
            grad_right_batch_stride = 0 if right_broadcast else grad_right_buffer.stride(0)
        else:
            grad_right_buffer = right
            grad_right_batch_stride = 0

        block_left_dim = _bucket_coupling_dim(max_left_dim)
        block_right_dim = _bucket_coupling_dim(max_right_dim)
        block_output_dim = _adjoint_block_size(_bucket_coupling_dim(max_output_dim), input_precision)
        has_weights = weights is not None and weight_numel > 0
        if need_weights and has_weights:
            weights_rows = 1 if weights_broadcast else batches
            partial = (
                weights_broadcast
                or max_left_dim > block_left_dim
                or max_right_dim > block_right_dim
                or (has_dense_mode and max_output_dim > block_output_dim)
            )
            allocate = torch.zeros if weights_broadcast or has_zero_weighted_slice else torch.empty
            grad_weights_buffer = allocate(
                (weights_rows, weight_numel), dtype=work_dtype if partial else dtype, device=device
            )
            grad_weights_batch_stride = 0 if weights_broadcast else grad_weights_buffer.stride(0)
        else:
            grad_weights_buffer = left
            grad_weights_batch_stride = 0

        payload_words = _kernel_operand(payload_words64).view(torch.int32)
        _offset_0, _offset_1, offset_2, offset_3, offset_4, offset_5 = offsets
        backward_tiles = payload_words[offset_2:offset_3]
        backward_paths = payload_words[offset_3:offset_4]
        packed_coefficients = payload_words[offset_4:offset_5].view(work_dtype)

        plan = _resolve_plan(
            batches=batches,
            num_tiles=num_backward_tiles,
            max_dim=max(1, max_left_dim, max_right_dim),
            has_dense_mode=has_dense_mode,
            shared_weights=weights_broadcast,
            input_precision=input_precision,
            device=device,
        )
        weights_operand = weights if weights is not None else left
        weights_batch_stride, weights_col_stride = weights.stride() if weights is not None else (0, 0)

        plan_kernel._plan_backward[plan.grid](
            upstream,
            left,
            right,
            weights_operand,
            backward_tiles,
            backward_paths,
            packed_coefficients,
            grad_left_buffer,
            grad_right_buffer,
            grad_weights_buffer,
            batches,
            num_backward_tiles,
            *upstream.stride(),
            *left.stride(),
            *right.stride(),
            weights_batch_stride,
            weights_col_stride,
            grad_left_batch_stride,
            grad_right_batch_stride,
            grad_weights_batch_stride,
            DOUBLE=double,
            NEGATE_UPSTREAM=upstream.is_neg(),
            NEGATE_LEFT=left.is_neg(),
            NEGATE_RIGHT=right.is_neg(),
            NEGATE_WEIGHTS=(weights is not None and weights.is_neg()),
            SINGLE_MODE=single_mode,
            HAS_DENSE_MODE=has_dense_mode,
            NEED_LEFT=need_left,
            NEED_RIGHT=need_right,
            NEED_WEIGHTS=need_weights and has_weights,
            ATOMIC_GRAD_LEFT=left_broadcast,
            ATOMIC_GRAD_WEIGHTS=weights_broadcast,
            INPUT_PRECISION=plan.input_precision,
            BLOCK_LEFT_CHANNELS=block_left_channels,
            BLOCK_OUTPUT_CHANNELS=_adjoint_block_size(plan.config.block_output_channels, input_precision),
            BLOCK_LEFT_DIM=block_left_dim,
            BLOCK_RIGHT_DIM=block_right_dim,
            BLOCK_OUTPUT_DIM=block_output_dim,
            num_warps=plan.config.num_warps,
        )

        grad_left = (
            (grad_left_buffer.to(dtype) if grad_left_dtype != dtype else grad_left_buffer) if need_left else None
        )
        grad_right = (
            (grad_right_buffer.to(dtype) if grad_right_buffer.dtype != dtype else grad_right_buffer)
            if need_right
            else None
        )
        if need_weights and weights is not None:
            if weight_numel == 0:
                grad_weights = torch.zeros((1 if weights_broadcast else batches, 0), dtype=dtype, device=device)
            else:
                grad_weights = grad_weights_buffer.to(dtype)
        else:
            grad_weights = None
        return grad_left, grad_right, grad_weights
