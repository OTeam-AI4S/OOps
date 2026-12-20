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

from oops.core._math import _ceil_div
from oops.runtime import (
    cuda_device_caps,
    cuda_device_context,
    require_native_matmul_precision_state,
    require_triton_dot_precision,
)

from . import coupling_kernel
from .coupling_schedule import CouplingTensorProductProblem, _bucket_coupling_dim
from .profiles import resolve_coupling_schedule

_MODE_TO_CODE = {
    "uuu": 0,
    "uvu": 1,
    "uvuv": 2,
    "uvw": 3,
    "uuw": 4,
}


def _require_coupling_precision(dtype: torch.dtype, input_precision: str, native_matmul_state: int) -> None:
    if dtype == torch.float64:
        return
    require_native_matmul_precision_state("tensor_product", native_matmul_state)
    require_triton_dot_precision("tensor_product", dtype, None, input_precision)


def _output_channels_for_mode(
    connection_mode: str,
    left_channels: int,
    right_channels: int,
    weights: Tensor | None,
) -> int:
    if connection_mode in ("uvw", "uuw"):
        return 1 if weights is None else weights.shape[-1]
    if connection_mode in ("uvu", "uuu"):
        return left_channels
    if connection_mode == "uvuv":
        return left_channels * right_channels
    if connection_mode == "uvv":
        return right_channels
    raise ValueError(f"unsupported connection_mode {connection_mode!r}")


def _allocate_gradient_buffer(
    batches: int,
    trailing_shape: tuple[int, ...],
    batch_stride: int,
    dtype: torch.dtype,
    work_dtype: torch.dtype,
    device: torch.device,
    force_atomic: bool,
    *,
    force_work_dtype: bool = False,
) -> tuple[Tensor, int, bool, bool]:
    broadcast = batch_stride == 0 and batches > 1
    atomic = force_atomic or broadcast
    rows = 1 if broadcast else batches
    buffer_dtype = work_dtype if ((atomic or force_work_dtype) and dtype != work_dtype) else dtype
    if atomic:
        buffer = torch.zeros((rows, *trailing_shape), dtype=buffer_dtype, device=device)
    else:
        buffer = torch.empty((rows, *trailing_shape), dtype=buffer_dtype, device=device)
    row_stride = 0 if broadcast else buffer.stride(0)
    return buffer, row_stride, atomic, buffer_dtype != dtype


def _finalize_gradient_buffer(buffer: Tensor, cast_output: bool, dtype: torch.dtype) -> Tensor:
    return buffer.to(dtype) if cast_output else buffer


def _unpack_weight_strides(connection_mode: str, weights: Tensor | None) -> tuple[int, int, int, int]:
    if weights is None:
        return 0, 0, 0, 0
    if connection_mode == "uuu":
        batch_stride, left_stride = weights.stride()
        return batch_stride, left_stride, 0, 0
    if connection_mode in ("uvu", "uvuv"):
        batch_stride, left_stride, right_stride = weights.stride()
        return batch_stride, left_stride, right_stride, 0
    if connection_mode == "uvw":
        batch_stride, left_stride, right_stride, output_stride = weights.stride()
        return batch_stride, left_stride, right_stride, output_stride
    batch_stride, left_stride, output_stride = weights.stride()
    return batch_stride, left_stride, 0, output_stride


def _run_forward(
    left: Tensor,
    right: Tensor,
    coefficients: Tensor,
    weights: Tensor | None,
    connection_mode: str,
    scale: float,
    input_precision: str,
    native_matmul_state: int,
    *,
    verify_precision: bool = True,
) -> Tensor:
    if connection_mode == "uvv":
        transposed_weights = None if weights is None else weights.mT
        return _run_forward(
            right,
            left,
            coefficients.transpose(0, 1),
            transposed_weights,
            "uvu",
            scale,
            input_precision,
            native_matmul_state,
            verify_precision=verify_precision,
        )

    with cuda_device_context(left.device):
        if verify_precision and connection_mode in ("uvw", "uuw") and weights is not None:
            _require_coupling_precision(left.dtype, input_precision, native_matmul_state)
        has_weights = weights is not None

        batches, left_channels, left_dim = left.shape
        _, right_channels, right_dim = right.shape
        output_dim = coefficients.shape[2]
        output_channels = _output_channels_for_mode(connection_mode, left_channels, right_channels, weights)

        output = left.new_empty((batches, output_channels, output_dim))
        if not output.numel():
            return output

        shared_weights = has_weights and weights.stride(0) == 0 and batches > 1  # type: ignore[union-attr]
        target = cuda_device_caps(left.device)
        schedule = resolve_coupling_schedule(target)
        problem = CouplingTensorProductProblem(
            batches=batches,
            left_channels=left_channels,
            right_channels=right_channels,
            output_channels=output_channels,
            left_dim=left_dim,
            right_dim=right_dim,
            output_dim=output_dim,
            shared_weights=shared_weights,
        )
        config = schedule.select_config(problem)
        mode_code = _MODE_TO_CODE[connection_mode]
        dense_mode = connection_mode in ("uvw", "uuw")
        block_output_dim = 16 if dense_mode else _bucket_coupling_dim(output_dim)
        output_dim_tiles = _ceil_div(output_dim, block_output_dim)

        if connection_mode == "uuu":
            block_primary = config.block_batches
            base_tiles = _ceil_div(batches * left_channels, block_primary)
        elif connection_mode in ("uvu", "uvuv"):
            block_primary = config.block_left_channels
            base_tiles = batches * _ceil_div(left_channels, block_primary)
        else:
            block_primary = config.block_output_channels
            base_tiles = batches * _ceil_div(output_channels, block_primary)

        plan = schedule.resolve(problem, input_precision, base_tiles * output_dim_tiles)
        weights_operand = weights if weights is not None else left
        weight_strides = _unpack_weight_strides(connection_mode, weights)

        coupling_kernel._coupling_forward[plan.grid](
            left,
            right,
            coefficients,
            weights_operand,
            output,
            batches,
            left_channels,
            right_channels,
            output_channels,
            *left.stride(),
            *right.stride(),
            *coefficients.stride(),
            *weight_strides,
            left_dim,
            right_dim,
            output_dim,
            float(scale),
            MODE=mode_code,
            DOUBLE=(left.dtype == torch.float64),
            NEGATE_LEFT=left.is_neg(),
            NEGATE_RIGHT=right.is_neg(),
            NEGATE_COEFFICIENTS=coefficients.is_neg(),
            NEGATE_WEIGHTS=(weights is not None and weights.is_neg()),
            HAS_WEIGHTS=has_weights,
            INPUT_PRECISION=plan.input_precision,
            BLOCK_PRIMARY=block_primary,
            BLOCK_PAIRS=plan.config.block_pairs,
            BLOCK_OUTPUT_DIM=block_output_dim,
            num_warps=plan.config.num_warps,
        )
        return output


def _run_backward(
    upstream: Tensor,
    left: Tensor,
    right: Tensor,
    coefficients: Tensor,
    weights: Tensor | None,
    connection_mode: str,
    scale: float,
    input_precision: str,
    native_matmul_state: int,
    *,
    need_left: bool,
    need_right: bool,
    need_coefficients: bool,
    need_weights: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    if connection_mode == "uvv":
        transposed_weights = None if weights is None else weights.mT
        grad_right, grad_left, transposed_grad_coefficients, transposed_grad_weights = _run_backward(
            upstream,
            right,
            left,
            coefficients.transpose(0, 1),
            transposed_weights,
            "uvu",
            scale,
            input_precision,
            native_matmul_state,
            need_left=need_right,
            need_right=need_left,
            need_coefficients=need_coefficients,
            need_weights=need_weights,
        )
        return (
            grad_left,
            grad_right,
            None if transposed_grad_coefficients is None else transposed_grad_coefficients.transpose(0, 1),
            None if transposed_grad_weights is None else transposed_grad_weights.mT,
        )

    with cuda_device_context(left.device):
        if connection_mode in ("uvw", "uuw") and weights is not None:
            _require_coupling_precision(left.dtype, input_precision, native_matmul_state)
        if not (need_left or need_right or need_coefficients or need_weights):
            return None, None, None, None

        has_weights = weights is not None
        batches, left_channels, left_dim = left.shape
        _, right_channels, right_dim = right.shape
        output_dim = coefficients.shape[2]
        output_channels = upstream.shape[1]
        dtype = left.dtype
        double = dtype == torch.float64
        work_dtype = torch.float64 if double else torch.float32
        device = left.device

        if batches == 0:
            grad_left = left.new_zeros((0, left_channels, left_dim)) if need_left else None
            grad_right = right.new_zeros((0, right_channels, right_dim)) if need_right else None
            grad_coefficients = coefficients.new_zeros((left_dim, right_dim, output_dim)) if need_coefficients else None
            grad_weights = (
                weights.new_zeros((0, *weights.shape[1:])) if (need_weights and weights is not None) else None
            )
            return grad_left, grad_right, grad_coefficients, grad_weights

        weights_batch_stride_in = 0 if weights is None else weights.stride(0)
        shared_weights = has_weights and weights_batch_stride_in == 0 and batches > 1
        target = cuda_device_caps(device)
        schedule = resolve_coupling_schedule(target)
        problem = CouplingTensorProductProblem(
            batches=batches,
            left_channels=left_channels,
            right_channels=right_channels,
            output_channels=output_channels,
            left_dim=left_dim,
            right_dim=right_dim,
            output_dim=output_dim,
            shared_weights=shared_weights,
        )
        config = schedule.select_config(problem)
        mode_code = _MODE_TO_CODE[connection_mode]
        dense_mode = connection_mode in ("uvw", "uuw")
        pairwise = connection_mode == "uvw"
        block_left_dim = _bucket_coupling_dim(left_dim)
        block_right_dim = _bucket_coupling_dim(right_dim)
        block_output_dim = 16 if dense_mode else _bucket_coupling_dim(output_dim)

        if connection_mode == "uuu":
            block_primary = config.block_batches
            base_tiles = _ceil_div(batches * left_channels, block_primary)
            force_atomic_left = False
            force_atomic_right = False
            weights_trailing_shape: tuple[int, ...] = (left_channels,)
        elif connection_mode in ("uvu", "uvuv"):
            block_primary = config.block_left_channels
            channel_tiles = _ceil_div(left_channels, block_primary)
            base_tiles = batches * channel_tiles
            force_atomic_left = False
            force_atomic_right = channel_tiles > 1
            weights_trailing_shape = (left_channels, right_channels)
        else:
            block_primary = config.block_pairs
            pair_channels = left_channels * right_channels if pairwise else left_channels
            base_tiles = batches * _ceil_div(pair_channels, block_primary)
            force_atomic_left = pairwise and right_channels > 1
            force_atomic_right = pairwise and left_channels > 1
            weights_trailing_shape = (
                (left_channels, right_channels, output_channels) if pairwise else (left_channels, output_channels)
            )

        grad_left_buffer, grad_left_batch_stride, atomic_left, cast_left = (
            _allocate_gradient_buffer(
                batches,
                (left_channels, left_dim),
                left.stride(0),
                dtype,
                work_dtype,
                device,
                force_atomic_left,
                force_work_dtype=dense_mode,
            )
            if need_left
            else (left, 0, False, False)
        )
        grad_right_buffer, grad_right_batch_stride, atomic_right, cast_right = (
            _allocate_gradient_buffer(
                batches,
                (right_channels, right_dim),
                right.stride(0),
                dtype,
                work_dtype,
                device,
                force_atomic_right,
                force_work_dtype=dense_mode,
            )
            if need_right
            else (right, 0, False, False)
        )
        grad_coefficients_buffer = (
            torch.zeros((left_dim, right_dim, output_dim), dtype=work_dtype, device=device)
            if need_coefficients
            else coefficients
        )
        grad_weights_buffer, grad_weights_batch_stride, atomic_weights, cast_weights = (
            _allocate_gradient_buffer(
                batches,
                weights_trailing_shape,
                weights_batch_stride_in,
                dtype,
                work_dtype,
                device,
                False,
                force_work_dtype=True,
            )
            if (need_weights and has_weights)
            else (left, 0, False, False)
        )

        plan = schedule.resolve(problem, input_precision, base_tiles)
        weights_operand = weights if weights is not None else left
        weight_strides = _unpack_weight_strides(connection_mode, weights)

        coupling_kernel._coupling_backward[plan.grid](
            upstream,
            left,
            right,
            coefficients,
            weights_operand,
            grad_left_buffer,
            grad_right_buffer,
            grad_coefficients_buffer,
            grad_weights_buffer,
            batches,
            left_channels,
            right_channels,
            output_channels,
            *upstream.stride(),
            *left.stride(),
            *right.stride(),
            *coefficients.stride(),
            *weight_strides,
            grad_left_batch_stride,
            grad_right_batch_stride,
            grad_weights_batch_stride,
            left_dim,
            right_dim,
            output_dim,
            float(scale),
            MODE=mode_code,
            DOUBLE=double,
            NEGATE_UPSTREAM=upstream.is_neg(),
            NEGATE_LEFT=left.is_neg(),
            NEGATE_RIGHT=right.is_neg(),
            NEGATE_COEFFICIENTS=coefficients.is_neg(),
            NEGATE_WEIGHTS=(weights is not None and weights.is_neg()),
            HAS_WEIGHTS=has_weights,
            NEED_LEFT=need_left,
            NEED_RIGHT=need_right,
            NEED_COEFFICIENTS=need_coefficients,
            NEED_WEIGHTS=need_weights and has_weights,
            ATOMIC_GRAD_LEFT=atomic_left,
            ATOMIC_GRAD_RIGHT=atomic_right,
            ATOMIC_GRAD_WEIGHTS=atomic_weights,
            INPUT_PRECISION=plan.input_precision,
            BLOCK_PRIMARY=block_primary,
            BLOCK_OUTPUT_CHANNELS=plan.config.block_output_channels,
            BLOCK_LEFT_DIM=block_left_dim,
            BLOCK_RIGHT_DIM=block_right_dim,
            BLOCK_OUTPUT_DIM=block_output_dim,
            num_warps=plan.config.num_warps,
        )

        grad_left = _finalize_gradient_buffer(grad_left_buffer, cast_left, dtype) if need_left else None
        grad_right = _finalize_gradient_buffer(grad_right_buffer, cast_right, dtype) if need_right else None
        grad_coefficients = (
            (grad_coefficients_buffer.to(dtype) if work_dtype != dtype else grad_coefficients_buffer)
            if need_coefficients
            else None
        )
        grad_weights = (
            _finalize_gradient_buffer(grad_weights_buffer, cast_weights, dtype)
            if (need_weights and has_weights)
            else None
        )
        return grad_left, grad_right, grad_coefficients, grad_weights
