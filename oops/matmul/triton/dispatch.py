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

from dataclasses import replace

import torch
from torch import Tensor
from triton.tools.tensor_descriptor import TensorDescriptor

from oops.core import TargetDescriptor
from oops.runtime import cuda_device_caps, cuda_device_context, unsupported

from . import generic, sm90
from .profiles import SCHEDULE
from .schedule import GroupedMMProblem, GroupedMMProjectionPlan, GroupedMMWeightPlan


def _problem(
    input: Tensor, weight: Tensor, input_strides: tuple[int, ...], weight_strides: tuple[int, ...]
) -> GroupedMMProblem:
    return GroupedMMProblem(
        input.shape[0],
        weight.shape[0],
        input.shape[1],
        weight.shape[1],
        input.dtype,
        input_strides[1] in (0, 1) and (weight_strides[1] in (0, 1) or weight_strides[2] in (0, 1)),
    )


def _projection_plan(problem: GroupedMMProblem, target: TargetDescriptor) -> GroupedMMProjectionPlan:
    try:
        return SCHEDULE.projection(problem, target)
    except ValueError as error:
        raise unsupported("grouped_mm", str(error)) from error


def grouped_mm_projection_plan(problem: GroupedMMProblem, device: torch.device) -> GroupedMMProjectionPlan:
    return _projection_plan(problem, cuda_device_caps(device))


def _weight_plan(
    problem: GroupedMMProblem, target: TargetDescriptor, *, weight_tma: bool = False
) -> GroupedMMWeightPlan:
    try:
        return SCHEDULE.weight_gradient(
            problem, target, weight_tma=weight_tma, store_single_split=sm90._supports_target(target)
        )
    except ValueError as error:
        raise unsupported("grouped_mm", str(error)) from error


def grouped_mm_forward(
    input: Tensor,
    weight: Tensor,
    row_offsets: Tensor,
    input_precision: str,
    native_matmul_state: int,
    out: Tensor | None = None,
    *,
    prepared_dtype: torch.dtype | None = None,
    output_dtype: torch.dtype | None = None,
) -> Tensor:
    r"""Raw projection into an optional contiguous prepared-dtype destination."""
    dtype = prepared_dtype or input.dtype
    generic._require_precision(dtype, input_precision, native_matmul_state)
    device = input.device
    with cuda_device_context(device):
        if input.numel() == 0 or weight.numel() == 0:
            return (
                torch.zeros((input.shape[0], weight.shape[1]), device=device, dtype=output_dtype or dtype)
                if out is None
                else out.zero_()
            )
        if prepared_dtype is not None:
            input, weight = input.to(dtype), weight.to(dtype)
        return _project(input, weight, row_offsets, input_precision, native_matmul_state, out, output_dtype)


def _launch_grouped_mm_amp_forward(
    input: Tensor,
    weight: Tensor,
    row_offsets: Tensor,
    input_precision: str,
    native_matmul_state: int,
    dtype: torch.dtype,
    keep_input: bool,
    keep_weight: bool,
    compact: bool,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    generic._require_precision(dtype, input_precision, native_matmul_state)
    with cuda_device_context(input.device):
        if input.numel() == 0 or weight.numel() == 0:
            output = torch.zeros((input.shape[0], weight.shape[1]), device=input.device, dtype=dtype)
            input_snapshot, weight_snapshot = (
                torch.empty((1,) * value.ndim, device=value.device, dtype=dtype) if needed else None
                for value, needed in zip((input, weight), (keep_input, keep_weight), strict=True)
            )
            return output, input_snapshot, weight_snapshot
        memory_format = torch.contiguous_format if compact else torch.preserve_format
        cast_input = input.to(dtype, memory_format=memory_format if keep_input else torch.preserve_format)
        cast_weight = weight.to(dtype, memory_format=memory_format if keep_weight else torch.preserve_format)
        output = _project(
            cast_input,
            cast_weight,
            row_offsets,
            input_precision,
            native_matmul_state,
            None,
        )
        return output, cast_input if keep_input else None, cast_weight if keep_weight else None


def _project(input, weight, row_offsets, input_precision, native_matmul_state, out, output_dtype=None):
    row_offsets = row_offsets.resolve_neg().contiguous()
    target = cuda_device_caps(input.device)
    tma = sm90._supports_tma_problem(target, input, weight.shape[1]) and sm90._supports_projection(
        input, weight, out, before_resolve=True
    )
    if tma and (input.is_neg() or weight.is_neg()):
        input, weight = input.resolve_neg(), weight.resolve_neg()
        tma = sm90._supports_projection(input, weight, out)
    if tma:
        output = sm90._grouped_mm_forward(input, weight, row_offsets, input_precision, native_matmul_state, out)
        return output if output_dtype is None else output.to(output_dtype)
    problem = _problem(input, weight, input.stride(), weight.stride())
    plan = _projection_plan(problem, target)
    return generic._launch_forward(input, weight, row_offsets, input_precision, plan, out, output_dtype)


def grouped_mm_weight_gradient(
    grad_output: Tensor,
    input: Tensor,
    row_offsets: Tensor,
    input_precision: str,
    native_matmul_state: int,
    accumulator: Tensor | None = None,
    *,
    output_dtype: torch.dtype = torch.float32,
) -> Tensor:
    r"""Accumulate in FP32, then store in the output dtype or add to the owned FP32 accumulator."""
    generic._require_precision(input.dtype, input_precision, native_matmul_state)
    device = input.device
    with cuda_device_context(device):
        row_offsets = row_offsets.resolve_neg().contiguous()
        target = cuda_device_caps(device)
        tma = sm90._supports_tma_problem(target, input, grad_output.shape[1])
        if tma and sm90._supports_weight_gradient(input, grad_output, accumulator, before_resolve=True):
            return sm90._grouped_mm_weight_gradient(
                grad_output.resolve_neg(),
                input.resolve_neg(),
                row_offsets,
                input_precision,
                native_matmul_state,
                accumulator,
                output_dtype=output_dtype,
            )
        tma_layout = tma and sm90._supports_weight_tiles(input, grad_output, before_resolve=True)
        problem = GroupedMMProblem(
            input.shape[0],
            row_offsets.shape[0] - 1,
            input.shape[1],
            grad_output.shape[1],
            input.dtype,
            input.stride(1) in (0, 1) and grad_output.stride(1) in (0, 1),
        )
        tma_repack = tma_layout and not problem.unit_or_broadcast_channels
        plan = _weight_plan(
            replace(problem, unit_or_broadcast_channels=True) if tma_repack else problem,
            target,
            weight_tma=tma_layout,
        )
        use_weight_tiles = tma_layout and sm90._uses_weight_tiles(plan.config)
        if tma_repack and not use_weight_tiles:
            plan = _weight_plan(problem, target)
        reduction_rows, num_stages = plan.config.reduction_rows, plan.config.num_stages
        descriptors: tuple[TensorDescriptor | None, TensorDescriptor | None] = (None, None)
        if use_weight_tiles:
            input, grad_output = input.resolve_neg(), grad_output.resolve_neg()
            reduction_rows, num_stages, descriptors = sm90._weight_tile(input, grad_output, plan.config)
        return generic._launch_weight_gradients(
            grad_output,
            input,
            row_offsets,
            input_precision,
            plan,
            accumulator,
            output_dtype,
            reduction_rows=reduction_rows,
            num_stages=num_stages,
            descriptors=descriptors,
        )


def grouped_mm_backward(
    grad_output: Tensor,
    input: Tensor | None,
    weight: Tensor | None,
    row_offsets: Tensor | None,
    input_precision: str,
    native_matmul_state: int,
    live: int,
    dtype: torch.dtype,
    input_dtype: torch.dtype,
    need_grad_input: bool,
    need_grad_weight: bool,
) -> tuple[Tensor | None, Tensor | None]:
    generic._require_precision(dtype, input_precision, native_matmul_state)
    if not live:
        return (
            torch.zeros((1, 1), device=grad_output.device, dtype=input_dtype) if need_grad_input else None,
            torch.zeros((1, 1, 1), device=grad_output.device, dtype=dtype) if need_grad_weight else None,
        )
    assert row_offsets is not None
    weight_transposed = weight.transpose(-2, -1) if weight is not None else None
    if input is not None and weight_transposed is not None:
        prepare_grad = (
            grad_output.dtype == dtype
            and grad_output.is_neg()
            and sm90._supports_tma_problem(
                cuda_device_caps(grad_output.device), grad_output, weight_transposed.shape[1]
            )
            and sm90._supports_projection(grad_output, weight_transposed, None, before_resolve=True)
        )
        prepare_offsets = not row_offsets.is_contiguous() or row_offsets.is_neg()
        if prepare_grad or prepare_offsets:
            with cuda_device_context(input.device):
                if prepare_grad:
                    grad_output = grad_output.resolve_neg()
                if prepare_offsets:
                    row_offsets = row_offsets.resolve_neg().contiguous()
    grad_weight = (
        grouped_mm_weight_gradient(
            grad_output, input, row_offsets, input_precision, native_matmul_state, output_dtype=dtype
        )
        if input is not None
        else None
    )
    grad_input = (
        grouped_mm_forward(
            grad_output,
            weight_transposed,
            row_offsets,
            input_precision,
            native_matmul_state,
            output_dtype=None if input_dtype == dtype else input_dtype,
        )
        if weight_transposed is not None
        else None
    )
    return grad_input, grad_weight
