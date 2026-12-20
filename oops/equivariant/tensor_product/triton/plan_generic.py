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
from torch import Tensor

from oops.runtime import (
    cuda_device_caps,
    cuda_device_context,
    require_native_matmul_precision_state,
    require_triton_dot_precision,
)

from . import plan_kernel
from .coupling_schedule import _bucket_coupling_dim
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
        block_output_dim = (
            16 if (has_dense_mode or max_output_dim > 8) else _bucket_coupling_dim(max(1, max_output_dim))
        )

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
    payload_words: Tensor,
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
    input_precision: str,
    native_matmul_state: int,
    *,
    need_left: bool,
    need_right: bool,
    need_weights: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    del has_zero_weighted_slice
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

        left_broadcast = left.stride(0) == 0 and batches > 1
        right_broadcast = right.stride(0) == 0 and batches > 1
        weights_broadcast = weights is not None and weights.stride(0) == 0 and batches > 1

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

        has_weights = weights is not None and weight_numel > 0
        if need_weights and has_weights:
            weights_rows = 1 if weights_broadcast else batches
            grad_weights_buffer = torch.zeros((weights_rows, weight_numel), dtype=work_dtype, device=device)
            grad_weights_batch_stride = 0 if weights_broadcast else grad_weights_buffer.stride(0)
        else:
            grad_weights_buffer = left
            grad_weights_batch_stride = 0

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
        block_left_dim = _bucket_coupling_dim(max(1, max_left_dim))
        block_right_dim = _bucket_coupling_dim(max(1, max_right_dim))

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
            BLOCK_OUTPUT_CHANNELS=plan.config.block_output_channels,
            BLOCK_LEFT_DIM=block_left_dim,
            BLOCK_RIGHT_DIM=block_right_dim,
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
                grad_weights = grad_weights_buffer.to(dtype) if work_dtype != dtype else grad_weights_buffer
        else:
            grad_weights = None
        return grad_left, grad_right, grad_weights
