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

import math
from functools import lru_cache

import torch
from torch import Tensor

from oops.core import select_target_profile
from oops.core._math import _ceil_div
from oops.runtime import (
    CUDA_MAX_GRID_X,
    HALF_DTYPES,
    STANDARD_FLOAT_DTYPES,
    cuda_device_caps,
    cuda_device_context,
    empty_contiguous,
    is_external_fake,
)
from oops.runtime.cuda import launch_program_tiles

from . import kernel
from .profiles import SCHEDULES
from .profiles.sm89 import BACKWARD_ROW_TILE_TARGETS
from .schedule import AFFINE_PARTIAL_ROWS_PER_PARTITION, LayerNormPlan, LayerNormProblem, _resolve_backward_launch_tile

_AFFINE_WORKSPACE_BYTES = 128 << 20
_SUPPORTED_DTYPES = (*STANDARD_FLOAT_DTYPES, torch.float64)


def supports_layer_norm(
    input: Tensor,
    normalized_size: int,
    weight: Tensor | None = None,
    bias: Tensor | None = None,
    *,
    allow_empty: bool = False,
    affine_shape: tuple[int, ...] | None = None,
    autocast_affine: bool = False,
) -> bool:
    affine_shape = (normalized_size,) if affine_shape is None else affine_shape
    if not (
        input.is_cuda
        and input.dtype in _SUPPORTED_DTYPES
        and input.dim() >= len(affine_shape)
        and input.shape[-len(affine_shape) :] == affine_shape
        and normalized_size >= 0
    ):
        return False
    if input.dtype in HALF_DTYPES and weight is not None and bias is not None and weight.dtype != bias.dtype:
        return False
    for affine in (weight, bias):
        if affine is None:
            continue
        if affine.device != input.device or affine.shape != affine_shape:
            return False
        if not (
            affine.dtype == input.dtype
            or (affine.dtype is torch.float32 and input.dtype in HALF_DTYPES)
            or (autocast_affine and input.dtype is torch.float32 and affine.dtype in HALF_DTYPES)
        ):
            return False
    if allow_empty:
        return True
    if normalized_size == 0:
        return False
    if torch.compiler.is_compiling() or is_external_fake(input):
        torch._check(input.numel() > 0)
        return True
    return input.numel() > 0


def resolve_layer_norm_backward_plan(input: Tensor, *, full_backward: bool = False) -> LayerNormPlan:
    problem = LayerNormProblem(
        *_matrix_shape(input), input.dtype, packed_full_backward=full_backward and input.is_contiguous()
    )
    return SCHEDULES.resolve_backward(problem, target=cuda_device_caps(input.device))


@lru_cache(maxsize=32)
def _layer_norm_epsilon(eps: float, dtype: torch.dtype) -> float:
    if dtype != torch.float64 and abs(eps) > torch.finfo(torch.float32).max:
        return math.copysign(math.inf, eps)
    return eps


def _forward(input: Tensor, weight: Tensor | None, bias: Tensor | None, eps: float) -> Tensor:
    output = empty_contiguous(input.shape, device=input.device, dtype=input.dtype)
    _layer_norm_forward_into(input, weight, bias, output, eps)
    return output


def _backward(
    grad_output: Tensor,
    input: Tensor,
    weight: Tensor | None,
    bias: Tensor | None,
    mean: Tensor | None,
    rstd: Tensor | None,
    eps: float,
    input_dtype: torch.dtype,
    need_grad_input: bool,
    need_grad_weight: bool,
    need_grad_bias: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    _validate_layer_norm_backward_input(input, input_dtype, need_grad_input, need_grad_weight)
    if input.numel() == 0:
        return (
            empty_contiguous(input.shape, device=input.device, dtype=input.dtype) if need_grad_input else None,
            (
                torch.zeros((1,) * weight.ndim, device=weight.device, dtype=weight.dtype)
                if need_grad_weight and weight is not None
                else None
            ),
            (
                torch.zeros((1,) * bias.ndim, device=bias.device, dtype=bias.dtype)
                if need_grad_bias and bias is not None
                else None
            ),
        )
    plan = None
    if need_grad_input or need_grad_weight:
        plan = resolve_layer_norm_backward_plan(
            input, full_backward=need_grad_input and need_grad_weight and need_grad_bias and mean is None
        )
    return _run_backward(
        grad_output,
        input,
        weight,
        bias,
        mean,
        rstd,
        eps,
        need_grad_input,
        need_grad_weight,
        need_grad_bias,
        plan=plan,
    )


def _bias_backward(grad_output: Tensor, bias: Tensor, normalized_ndim: int = 1) -> Tensor:
    if grad_output.numel() == 0:
        return torch.zeros((1,) * bias.ndim, device=bias.device, dtype=bias.dtype)
    dims = tuple(range(grad_output.ndim - normalized_ndim))
    if dims:
        dtype = torch.promote_types(grad_output.dtype, bias.dtype)
        gradient = grad_output.sum(dim=dims, dtype=dtype).to(bias.dtype)
    else:
        gradient = grad_output.to(dtype=bias.dtype, memory_format=torch.contiguous_format, copy=True)
    return gradient.reshape(bias.shape)


def _run_backward(
    grad_output: Tensor,
    input: Tensor,
    weight: Tensor | None,
    bias: Tensor | None,
    mean: Tensor | None,
    rstd: Tensor | None,
    eps: float,
    need_grad_input: bool,
    need_grad_weight: bool,
    need_grad_bias: bool,
    *,
    plan: LayerNormPlan | None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    if need_grad_bias and bias is not None and not (need_grad_input or need_grad_weight):
        return None, None, _bias_backward(grad_output, bias)
    assert plan is not None
    grad_input = torch.empty(input.shape, device=input.device, dtype=input.dtype) if need_grad_input else None
    grad_weight = (
        torch.empty(weight.shape, device=weight.device, dtype=weight.dtype)
        if need_grad_weight and weight is not None
        else None
    )
    grad_bias = (
        torch.empty(bias.shape, device=bias.device, dtype=bias.dtype) if need_grad_bias and bias is not None else None
    )
    grad_weight, grad_bias = triton_layer_norm_backward_into(
        grad_output,
        input,
        weight,
        bias,
        mean,
        rstd,
        eps,
        grad_input,
        need_grad_weight,
        need_grad_bias,
        plan=plan,
        grad_weight=grad_weight,
        grad_bias=grad_bias,
    )
    return (
        grad_input,
        grad_weight,
        grad_bias,
    )


def triton_layer_norm_backward_into(
    grad_output: Tensor,
    input: Tensor,
    weight: Tensor | None,
    bias: Tensor | None,
    mean: Tensor | None,
    rstd: Tensor | None,
    eps: float,
    grad_input: Tensor | None,
    need_grad_weight: bool,
    need_grad_bias: bool,
    *,
    plan: LayerNormPlan,
    grad_weight: Tensor | None = None,
    grad_bias: Tensor | None = None,
) -> tuple[Tensor | None, Tensor | None]:
    r"""Write requested VJPs into caller storage, allocating missing affine outputs in the accumulation dtype.

    grad_input is contiguous, matches input shape/device/dtype, and does not alias
    inputs; None omits that VJP. The plan describes the rows. Statistics are both
    supplied or both absent. Affine destinations are contiguous feature vectors
    on the input device and round the sum to their storage dtype.
    Unrequested affine VJPs are None.
    """
    with cuda_device_context(input.device):
        grad_is_scalar = not grad_output.is_contiguous() and all(
            extent == 1 or stride == 0 for extent, stride in zip(grad_output.shape, grad_output.stride(), strict=True)
        )
        if grad_is_scalar:
            grad_output, grad_row_map = grad_output.as_strided((), ()).resolve_neg(), _PACKED_ROWS
        else:
            grad_output, grad_row_map = _row_addressing(grad_output, strided_columns=True, multi_axis=True)
        need_grad_input = grad_input is not None
        weight_layout = (weight.stride(-1), weight.is_neg()) if need_grad_input and weight is not None else (1, False)
        mean = None if mean is None else mean.resolve_neg().contiguous()
        rstd = None if rstd is None else rstd.resolve_neg().contiguous()
        if (mean is None) != (rstd is None):
            raise ValueError("mean and rstd must either both be present or both be absent")
        has_weight = weight is not None
        has_stats = mean is not None
        need_grad_weight = need_grad_weight and has_weight
        need_grad_bias = need_grad_bias and bias is not None
        if need_grad_input or need_grad_weight:
            input, row_map = _row_addressing(input, strided_columns=True, multi_axis=True)
        else:
            row_map = _PACKED_ROWS
        weight_pointer = input if weight is None else weight
        mean_pointer = input if mean is None else mean
        rstd_pointer = input if rstd is None else rstd
        num_rows, num_columns = _matrix_shape(input)
        accumulator_dtype = torch.float64 if grad_output.dtype == torch.float64 else torch.float32
        affine_inputs = int(need_grad_weight) + int(need_grad_bias)
        num_blocks = plan.grid[0]
        blocks_per_wave = min(num_blocks, CUDA_MAX_GRID_X)
        if affine_inputs:
            block_bytes = affine_inputs * num_columns * accumulator_dtype.itemsize
            blocks_per_wave = min(blocks_per_wave, max(1, _AFFINE_WORKSPACE_BYTES // block_bytes))
        grad_affine_partial = (
            torch.empty((affine_inputs, blocks_per_wave, num_columns), device=input.device, dtype=accumulator_dtype)
            if affine_inputs
            else input
        )

        row_tiles = select_target_profile(
            None, target=cuda_device_caps(input.device), profiles=BACKWARD_ROW_TILE_TARGETS
        )
        rows_per_tile, num_warps = _resolve_backward_launch_tile(
            plan,
            num_columns,
            input.dtype,
            row_tiles=row_tiles,
            need_grad_input=need_grad_input,
            need_grad_weight=need_grad_weight,
            need_grad_bias=need_grad_bias,
        )
        grad_weight = (
            (
                grad_weight
                if grad_weight is not None
                else torch.empty(num_columns, device=input.device, dtype=accumulator_dtype)
            )
            if need_grad_weight
            else None
        )
        grad_bias = (
            (
                grad_bias
                if grad_bias is not None
                else torch.empty(num_columns, device=input.device, dtype=accumulator_dtype)
            )
            if need_grad_bias
            else None
        )
        multiple_waves = num_blocks > blocks_per_wave
        accumulated_weight = grad_weight
        accumulated_bias = grad_bias
        if multiple_waves:
            if grad_weight is not None:
                accumulated_weight = torch.empty_like(grad_weight, dtype=accumulator_dtype)
            if grad_bias is not None:
                accumulated_bias = torch.empty_like(grad_bias, dtype=accumulator_dtype)
        for block_start in range(0, num_blocks, blocks_per_wave):
            wave_blocks = min(blocks_per_wave, num_blocks - block_start)
            kernel._layer_norm_backward[(wave_blocks,)](
                grad_output,
                input,
                weight_pointer,
                mean_pointer,
                rstd_pointer,
                input if grad_input is None else grad_input,
                grad_affine_partial,
                block_start,
                num_rows,
                num_columns,
                *row_map,
                *grad_row_map,
                has_weight,
                has_stats,
                need_grad_input,
                need_grad_weight,
                need_grad_bias,
                _layer_norm_epsilon(eps, accumulator_dtype),
                plan.block_rows,
                plan.block_columns,
                rows_per_tile,
                grad_is_scalar=grad_is_scalar,
                input_column_stride=input.stride(-1),
                grad_column_stride=1 if grad_is_scalar else grad_output.stride(-1),
                weight_layout=weight_layout,
                num_warps=num_warps,
            )

            if affine_inputs:
                last_wave = block_start + wave_blocks == num_blocks
                _reduce_affine_wave(
                    grad_affine_partial,
                    wave_blocks,
                    grad_weight if last_wave else accumulated_weight,
                    grad_bias if last_wave else accumulated_bias,
                    None if block_start == 0 else accumulated_weight,
                    None if block_start == 0 else accumulated_bias,
                )
        return grad_weight, grad_bias


def _layer_norm_forward_into(
    input: Tensor,
    weight: Tensor | None,
    bias: Tensor | None,
    output: Tensor,
    eps: float,
) -> None:
    r"""Write LayerNorm into caller-owned contiguous output storage.

    Input is admitted CUDA storage, normalized over its final dimension.
    Affine tensors are feature vectors. Output matches input shape and device.
    Its dtype matches the input or is FP16/BF16 for FP32 input. Output must not
    alias inputs. This executor creates no autograd node.
    """
    if input.numel() == 0:
        return
    with cuda_device_context(input.device):
        weight_layout = (weight.stride(-1), weight.is_neg()) if weight is not None else (1, False)
        bias_layout = (bias.stride(-1), bias.is_neg()) if bias is not None else (1, False)
        has_weight, has_bias = weight is not None, bias is not None
        input, row_map = _row_addressing(input, strided_columns=True, multi_axis=True)
        # input is an inert pointer for absent affine parameters.
        weight = input if weight is None else weight
        bias = input if bias is None else bias
        num_rows, num_columns = _matrix_shape(input)
        plan = SCHEDULES.resolve_forward(LayerNormProblem(num_rows, num_columns, input.dtype))
        launch_program_tiles(
            kernel._layer_norm_forward,
            plan.grid[0],
            input,
            weight,
            bias,
            output,
            num_rows,
            num_columns,
            *row_map,
            _layer_norm_epsilon(eps, input.dtype),
            has_weight,
            has_bias,
            plan.block_rows,
            plan.block_columns,
            input_column_stride=input.stride(-1),
            weight_layout=weight_layout,
            bias_layout=bias_layout,
            num_warps=plan.num_warps,
        )


def _reduce_affine_wave(
    partials: Tensor,
    blocks: int,
    grad_weight: Tensor | None,
    grad_bias: Tensor | None,
    previous_weight: Tensor | None,
    previous_bias: Tensor | None,
) -> None:
    need_weight = grad_weight is not None
    need_bias = grad_bias is not None
    channels = partials.shape[-1]
    column_blocks = _ceil_div(channels, 16)
    partitions = min(
        _ceil_div(blocks, AFFINE_PARTIAL_ROWS_PER_PARTITION),
        _ceil_div(256, column_blocks),
    )
    if partitions > 1:
        reduced = torch.empty(
            (int(need_weight) + int(need_bias), partitions, channels), device=partials.device, dtype=partials.dtype
        )
        kernel._layer_norm_affine_backward_reduce.run(
            partials,
            reduced[0] if need_weight else partials,
            reduced[int(need_weight)] if need_bias else partials,
            partials,
            partials,
            blocks,
            channels,
            need_weight,
            need_bias,
            False,
            64,
            16,
            _ceil_div(blocks, partitions * 64) * 64,
            grid=(column_blocks, partitions),
            warmup=False,
            num_warps=2,
        )
        partials = reduced
        blocks = partitions
    kernel._layer_norm_affine_backward_reduce.run(
        partials,
        partials if grad_weight is None else grad_weight,
        partials if grad_bias is None else grad_bias,
        partials if previous_weight is None else previous_weight,
        partials if previous_bias is None else previous_bias,
        blocks,
        channels,
        need_weight,
        need_bias,
        previous_weight is not None or previous_bias is not None,
        64,
        16,
        _ceil_div(blocks, 64) * 64,
        grid=(column_blocks, 1),
        warmup=False,
        num_warps=2,
    )


def _validate_layer_norm_backward_input(
    input: Tensor,
    input_dtype: torch.dtype,
    need_grad_input: bool,
    need_grad_weight: bool,
) -> None:
    if input_dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"invalid LayerNorm input dtype metadata: {input_dtype}")
    if (need_grad_input or need_grad_weight) and input.dtype is not input_dtype:
        raise ValueError("LayerNorm backward input dtype metadata does not match its required input tensor")


def _matrix_shape(input: Tensor) -> tuple[int, int]:
    num_columns = input.shape[-1]
    return input.numel() // num_columns, num_columns


_RowMap = tuple[bool, int, int, int, tuple[int, ...], tuple[int, ...]]
_PACKED_ROWS: _RowMap = (False, 0, 0, 0, (), ())


def _row_addressing(
    input: Tensor, *, strided_columns: bool = False, multi_axis: bool = False
) -> tuple[Tensor, _RowMap]:
    r"""Return input and its row-start map.

    For two leading stride groups, row r starts at
    (r // inner_rows) * outer_stride + (r % inner_rows) * inner_stride.
    """
    input = input.resolve_neg()
    if input.is_contiguous():
        return input, _PACKED_ROWS
    if not strided_columns and input.stride(-1) != 1:
        return input.contiguous(), _PACKED_ROWS
    extents: list[int] = []
    strides: list[int] = []
    for extent, stride in zip(input.shape[:-1], input.stride()[:-1]):
        if extent == 1:
            continue
        if extents and strides[-1] == stride * extent:
            extents[-1] *= extent
            strides[-1] = stride
        else:
            extents.append(extent)
            strides.append(stride)
    if not extents:
        return input, _PACKED_ROWS
    if len(extents) > 2:
        if multi_axis:
            return input, (True, 0, 0, 0, tuple(extents), tuple(strides))
        return input.contiguous(), _PACKED_ROWS
    if len(extents) == 1:
        return input, (True, extents[0], strides[0], 0, (), ())
    return input, (True, extents[1], strides[1], strides[0], (), ())
