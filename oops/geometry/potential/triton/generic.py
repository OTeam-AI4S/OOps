# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.core.math import ceil_div
from oops.runtime import (
    INT32_MAX,
    MetadataCache,
    cuda_device_caps,
    cuda_device_context,
    empty_contiguous,
    unsupported,
)

from ..layout import (
    aligned_broadcast_strides,
    classify_nd_reduction_mode,
    collapse_joint_layout,
    contiguous_strides,
    fast_broadcast_shapes,
)
from . import kernel
from .profiles import resolve_linear_flat_bottom_schedule
from .schedule import LinearFlatBottomPlan, LinearFlatBottomProblem

_TRITON_DTYPE_MAP = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
    torch.float64: tl.float64,
}


def _classify_operand_mode(shape: tuple[int, ...], strides: tuple[int, ...]) -> int:
    # 0 = scalar, 1 = contiguous, 2 = general strides, 3 = shared columns, 4 = one value per row.
    if all(stride == 0 for stride in strides):
        return 0
    if len(shape) > 1 and strides[-1] == 1 and not any(strides[:-1]):
        return 3
    if strides[-1] == 0:
        return 4
    expected = 1
    for size, stride in zip(reversed(shape), reversed(strides), strict=True):
        if stride != expected:
            return 2
        expected *= size
    return 1


def _tile_layout(
    shape: tuple[int, ...],
    count: int,
    plan: LinearFlatBottomPlan,
) -> tuple[int, int, int, int, int]:
    # A program reuses its column parameters across a shard of rows.
    # Pack short rows into the same tile to keep the remaining lanes busy.
    columns = shape[-1]
    rows = count // columns
    block_columns = min(plan.block_elements, triton.next_power_of_2(columns))
    block_rows = plan.block_elements // block_columns if len(shape) > 1 else 1
    column_tiles = ceil_div(columns, block_columns)
    row_tiles = ceil_div(rows, block_rows)
    column_programs = min(column_tiles, plan.programs)
    # Allocate whole row shards without exceeding the persistent grid budget.
    row_programs = min(row_tiles, plan.programs // column_programs)
    return rows, column_programs, row_programs, block_rows, block_columns


def _refine_reduction_mode(
    base_mode: int,
    grad_strides: tuple[int, ...],
    row_programs: int,
) -> int:
    if base_mode != 3:
        return base_mode
    if grad_strides[-1] == 1 and not any(grad_strides[:-1]):
        return 6 if row_programs == 1 else 5
    if grad_strides[-1] == 0:
        return 4
    return 3


def _allocate_gradient_buffers(
    operands: tuple[Tensor, ...],
    needs: tuple[bool, ...],
    numels: tuple[int, ...],
    direct_flags: tuple[bool, ...],
    device: torch.device,
    dtype: torch.dtype,
    work_dtype: torch.dtype,
    *,
    allow_shared_storage: bool,
) -> tuple[list[Tensor], Tensor | None, list[tuple[int, int] | None]]:
    buffers: list[Tensor | None] = [None] * len(operands)
    packed_slices: list[tuple[int, int] | None] = [None] * len(operands)
    reduced_indices: list[int] = []
    total_elements = 0

    for index, (operand, needed, operand_numel, is_direct) in enumerate(
        zip(operands, needs, numels, direct_flags, strict=True)
    ):
        if not needed:
            buffers[index] = operands[0]
        elif is_direct:
            buffers[index] = torch.empty(operand.shape, device=device, dtype=dtype)
        elif not allow_shared_storage:
            buffers[index] = torch.zeros(operand.shape, device=device, dtype=work_dtype)
        else:
            reduced_indices.append(index)
            packed_slices[index] = (total_elements, total_elements + operand_numel)
            total_elements += operand_numel

    packed: Tensor | None = None
    if len(reduced_indices) == 1 and work_dtype is dtype:
        only = reduced_indices[0]
        buffers[only] = torch.zeros(operands[only].shape, device=device, dtype=work_dtype)
        packed_slices[only] = None
    elif reduced_indices:
        packed = torch.zeros((total_elements,), device=device, dtype=work_dtype)
        for index in reduced_indices:
            start, stop = packed_slices[index]  # type: ignore[misc]
            buffers[index] = packed[start:stop].view(operands[index].shape)

    return buffers, packed, packed_slices  # type: ignore[return-value]


def _finalize_gradient_buffers(
    operands: tuple[Tensor, ...],
    needs: tuple[bool, ...],
    buffers: list[Tensor],
    packed: Tensor | None,
    packed_slices: list[tuple[int, int] | None],
    dtype: torch.dtype,
) -> list[Tensor | None]:
    packed_cast = packed.to(dtype) if (packed is not None and packed.dtype is not dtype) else packed
    results: list[Tensor | None] = []
    for index, (operand, needed, buffer) in enumerate(zip(operands, needs, buffers, strict=True)):
        if not needed:
            results.append(None)
        elif packed_cast is not packed and packed_slices[index] is not None:
            assert packed_cast is not None
            start, stop = packed_slices[index]  # type: ignore[misc]
            results.append(packed_cast[start:stop].view(operand.shape))
        else:
            results.append(buffer if buffer.dtype is dtype else buffer.to(dtype))
    return results


@dataclass(frozen=True, slots=True)
class _LinearFlatBottomForwardDispatchPlan:
    output_shape: tuple[int, ...]
    count: int
    extra_args: tuple[object, ...]
    programs: int
    num_warps: int


@dataclass(frozen=True, slots=True)
class _LinearFlatBottomBackwardDispatchPlan:
    count: int
    numels: tuple[int, int, int, int]
    direct_flags: tuple[bool, bool, bool, bool]
    work_dtype: torch.dtype
    extra_args: tuple[object, ...]
    programs: int
    num_warps: int


_LINEAR_FLAT_BOTTOM_FORWARD_CACHE: MetadataCache[tuple[object, ...], _LinearFlatBottomForwardDispatchPlan] = (
    MetadataCache(256)
)
_LINEAR_FLAT_BOTTOM_BACKWARD_CACHE: MetadataCache[tuple[object, ...], _LinearFlatBottomBackwardDispatchPlan] = (
    MetadataCache(256)
)


def _build_linear_flat_bottom_forward_plan(
    value: Tensor,
    slope: Tensor,
    lower_bound: Tensor,
    upper_bound: Tensor,
    is_derivative: bool,
) -> _LinearFlatBottomForwardDispatchPlan:
    output_shape = fast_broadcast_shapes(value.shape, slope.shape, lower_bound.shape, upper_bound.shape)
    count = math.prod(output_shape)
    if count == 0:
        return _LinearFlatBottomForwardDispatchPlan(output_shape, 0, (), 0, 4)

    operands = (value, slope, lower_bound, upper_bound)
    aligned = tuple(aligned_broadcast_strides(op.shape, op.stride(), output_shape) for op in operands)
    collapsed_shape, collapsed_strides = collapse_joint_layout(output_shape, aligned)
    rank = len(collapsed_shape)

    target = cuda_device_caps(value.device)
    plan = resolve_linear_flat_bottom_schedule(target).resolve(
        LinearFlatBottomProblem(elements=count, rank=rank, dtype=value.dtype, backward=False),
        target=target,
    )

    modes = tuple(_classify_operand_mode(collapsed_shape, strides) for strides in collapsed_strides)
    stride_args = tuple(
        strides if mode in (2, 4) else () for strides, mode in zip(collapsed_strides, modes, strict=True)
    )
    rows, column_programs, row_programs, block_rows, block_columns = _tile_layout(collapsed_shape, count, plan)
    extra_args: tuple[object, ...] = (
        rows,
        collapsed_shape[-1],
        column_programs,
        row_programs,
        collapsed_shape[1:-1],
        *stride_args,
        rank,
        *modes,
        *(op.is_neg() for op in operands),
        is_derivative,
        value.dtype is torch.float64,
        count > INT32_MAX,
        block_rows,
        block_columns,
    )
    return _LinearFlatBottomForwardDispatchPlan(
        output_shape, count, extra_args, column_programs * row_programs, plan.num_warps
    )


def _run_linear_flat_bottom_forward(
    value: Tensor,
    slope: Tensor,
    lower_bound: Tensor,
    upper_bound: Tensor,
    *,
    is_derivative: bool,
) -> Tensor:
    key = (
        value.device.index,
        value.dtype,
        is_derivative,
        *((op.shape, op.stride(), op.is_neg()) for op in (value, slope, lower_bound, upper_bound)),
    )
    dispatch_plan = _LINEAR_FLAT_BOTTOM_FORWARD_CACHE.get(key)
    if dispatch_plan is None:
        dispatch_plan = _LINEAR_FLAT_BOTTOM_FORWARD_CACHE.store(
            key, _build_linear_flat_bottom_forward_plan(value, slope, lower_bound, upper_bound, is_derivative)
        )
    if dispatch_plan.count == 0:
        return empty_contiguous(dispatch_plan.output_shape, device=value.device, dtype=value.dtype)

    output = torch.empty(dispatch_plan.output_shape, device=value.device, dtype=value.dtype)
    with cuda_device_context(value.device):
        kernel._linear_flat_bottom_forward.run(
            value,
            slope,
            lower_bound,
            upper_bound,
            output,
            *dispatch_plan.extra_args,
            grid=(dispatch_plan.programs,),
            warmup=False,
            num_warps=dispatch_plan.num_warps,
            enable_fp_fusion=False,
        )
    return output


def _build_linear_flat_bottom_backward_plan(
    value: Tensor,
    slope: Tensor,
    lower_bound: Tensor,
    upper_bound: Tensor,
    upstream: Tensor,
    needs: tuple[bool, bool, bool, bool],
    is_derivative: bool,
) -> _LinearFlatBottomBackwardDispatchPlan:
    dtype = value.dtype
    double = dtype is torch.float64
    work_dtype = torch.float64 if double else torch.float32
    output_shape = tuple(upstream.shape)
    count = math.prod(output_shape)
    operands = (value, slope, lower_bound, upper_bound)
    numels = (value.numel(), slope.numel(), lower_bound.numel(), upper_bound.numel())
    if count == 0:
        return _LinearFlatBottomBackwardDispatchPlan(0, numels, (True, True, True, True), work_dtype, (), 1, 4)

    all_inputs = (*operands, upstream)
    zero_strides = (0,) * len(output_shape)
    aligned_inputs = [
        zero_strides if (is_derivative and idx == 1) else aligned_broadcast_strides(op.shape, op.stride(), output_shape)
        for idx, op in enumerate(all_inputs)
    ]
    aligned_accumulators = [
        (
            aligned_broadcast_strides(op.shape, contiguous_strides(op.shape), output_shape)
            if (needed and 1 < operand_numel < count)
            else zero_strides
        )
        for op, needed, operand_numel in zip(operands, needs, numels, strict=True)
    ]

    collapsed_shape, collapsed_all = collapse_joint_layout(output_shape, (*aligned_inputs, *aligned_accumulators))
    rank = len(collapsed_shape)
    input_strides, accumulator_strides = collapsed_all[:5], collapsed_all[5:]

    target = cuda_device_caps(value.device)
    plan = resolve_linear_flat_bottom_schedule(target).resolve(
        LinearFlatBottomProblem(elements=count, rank=rank, dtype=dtype, backward=True),
        target=target,
    )

    input_modes = tuple(
        0 if (is_derivative and idx == 1) else _classify_operand_mode(collapsed_shape, strides)
        for idx, strides in enumerate(input_strides)
    )
    rows, column_programs, row_programs, block_rows, block_columns = _tile_layout(collapsed_shape, count, plan)
    reduce_modes = tuple(
        _refine_reduction_mode(
            classify_nd_reduction_mode(needed, operand_numel, count),
            grad_strides,
            row_programs,
        )
        for needed, operand_numel, grad_strides in zip(needs, numels, accumulator_strides, strict=True)
    )

    input_stride_args = tuple(s if m in (2, 4) else () for s, m in zip(input_strides, input_modes, strict=True))
    grad_stride_args = tuple(s if m in (3, 4) else () for s, m in zip(accumulator_strides, reduce_modes, strict=True))
    direct_flags = tuple(mode in (1, 6) for mode in reduce_modes)

    extra_args: tuple[object, ...] = (
        rows,
        collapsed_shape[-1],
        column_programs,
        row_programs,
        collapsed_shape[1:-1],
        *input_stride_args,
        *grad_stride_args,
        rank,
        *input_modes,
        *reduce_modes,
        *(op.is_neg() for op in all_inputs),
        is_derivative,
        double,
        count > INT32_MAX,
        block_rows,
        block_columns,
    )
    return _LinearFlatBottomBackwardDispatchPlan(
        count,
        numels,
        direct_flags,  # type: ignore[arg-type]
        work_dtype,
        extra_args,
        column_programs * row_programs,
        plan.num_warps,
    )


def _check_linear_flat_bottom_backward_determinism(
    operator: str,
    output_shape: tuple[int | torch.SymInt, ...],
    operands: tuple[Tensor, ...],
    needs: tuple[bool, ...],
    *,
    warn: bool,
) -> None:
    if not torch.are_deterministic_algorithms_enabled():
        return
    count = math.prod(output_shape)
    reduces = any(
        needed and statically_known_true((count > 1) & (operand.numel() < count))
        for operand, needed in zip(operands, needs, strict=True)
    )
    if not reduces:
        return
    message = f"{operator} CUDA broadcast gradients use nondeterministic floating-point atomics"
    if not torch.is_deterministic_algorithms_warn_only_enabled():
        raise unsupported(operator, message)
    if warn:
        warnings.warn(message, UserWarning, stacklevel=3)


def _run_linear_flat_bottom_backward(
    value: Tensor,
    slope: Tensor,
    lower_bound: Tensor,
    upper_bound: Tensor,
    upstream: Tensor,
    need_value: bool,
    need_slope: bool,
    need_lower_bound: bool,
    need_upper_bound: bool,
    *,
    is_derivative: bool,
    allow_shared_storage: bool = False,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    if is_derivative:
        need_value = need_lower_bound = need_upper_bound = False
    needs = (need_value, need_slope, need_lower_bound, need_upper_bound)
    if not any(needs):
        return None, None, None, None

    operands = (value, slope, lower_bound, upper_bound)
    operator = "linear_flat_bottom_derivative" if is_derivative else "linear_flat_bottom_energy"
    _check_linear_flat_bottom_backward_determinism(operator, tuple(upstream.shape), operands, needs, warn=True)
    device, dtype = value.device, value.dtype
    key = (
        device.index,
        dtype,
        is_derivative,
        needs,
        *((op.shape, op.stride(), op.is_neg()) for op in (*operands, upstream)),
    )
    dispatch_plan = _LINEAR_FLAT_BOTTOM_BACKWARD_CACHE.get(key)
    if dispatch_plan is None:
        dispatch_plan = _LINEAR_FLAT_BOTTOM_BACKWARD_CACHE.store(
            key,
            _build_linear_flat_bottom_backward_plan(
                value, slope, lower_bound, upper_bound, upstream, needs, is_derivative
            ),
        )

    if dispatch_plan.count == 0:
        return tuple(
            torch.zeros(op.shape, device=device, dtype=dtype) if needed else None
            for op, needed in zip(operands, needs, strict=True)
        )  # type: ignore[return-value]

    buffers, packed, slices = _allocate_gradient_buffers(
        operands,
        needs,
        dispatch_plan.numels,
        dispatch_plan.direct_flags,
        device,
        dtype,
        dispatch_plan.work_dtype,
        allow_shared_storage=allow_shared_storage,
    )
    with cuda_device_context(device):
        kernel._linear_flat_bottom_backward.run(
            value,
            slope,
            lower_bound,
            upper_bound,
            upstream,
            *buffers,
            *dispatch_plan.extra_args,
            grid=(dispatch_plan.programs,),
            warmup=False,
            num_warps=dispatch_plan.num_warps,
            enable_fp_fusion=False,
        )
    g0, g1, g2, g3 = _finalize_gradient_buffers(operands, needs, buffers, packed, slices, dtype)
    return g0, g1, g2, g3
