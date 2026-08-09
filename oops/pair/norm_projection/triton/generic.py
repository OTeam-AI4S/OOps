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

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from math import prod

import torch
from torch import Tensor
from triton import language as tl
from triton.runtime.errors import OutOfResources

from oops.core._math import _ceil_div, _next_power_of_two
from oops.normalization.layer_norm.triton.backend import LAYER_NORM_STATE_FIELDS
from oops.runtime import (
    STANDARD_FLOAT_DTYPES,
    TensorMetadataKey,
    copy_cuda_operand,
    cuda_device_caps_if_needed,
    cuda_device_context,
    empty_contiguous,
    is_external_fake,
    matmul_precision,
    require_triton_dot_precision,
    tensor_metadata_key,
    unsupported,
)
from oops.runtime.cuda import feature_grid, launch_program_tiles

from . import kernel
from .profiles import SCHEDULES
from .schedule import (
    NormProjectionPhase,
    NormProjectionProblem,
    ParameterBackwardPlan,
    ParameterReductionPlan,
    RowPlan,
)

_PROJECTION_DTYPES = {torch.float16: tl.float16, torch.bfloat16: tl.bfloat16, torch.float32: tl.float32}


@dataclass(frozen=True, slots=True)
class PreparedNormProjection:

    forward: RowPlan
    input_backward: RowPlan
    parameter_backward: ParameterBackwardPlan
    parameter_reduction: ParameterReductionPlan


def supports_norm_projection(
    pair: Tensor,
    norm_weight: Tensor,
    norm_bias: Tensor | None,
    projection_weight: Tensor,
    input_precision: str,
) -> bool:
    compiling = torch.compiler.is_compiling()
    if compiling:
        return _supports_norm_projection_tensors(pair, norm_weight, norm_bias, projection_weight, input_precision)
    pair_type = type(pair)
    if pair_type is not Tensor and pair_type is not torch.nn.Parameter and is_external_fake(pair):
        return _supports_norm_projection_tensors(
            pair,
            norm_weight,
            norm_bias,
            projection_weight,
            input_precision,
            cache=False,
        )
    return _cached_supports_norm_projection(
        tensor_metadata_key(pair),
        tensor_metadata_key(norm_weight),
        None if norm_bias is None else tensor_metadata_key(norm_bias),
        tensor_metadata_key(projection_weight),
        input_precision,
    )


def supports_prepared_norm_projection(
    pair: Tensor,
    norm_weight: Tensor,
    norm_bias: Tensor | None,
    projection_weight: Tensor,
    input_precision: str,
    *,
    compiling: bool,
) -> bool:
    pair_type = type(pair)
    external_fake = (
        not compiling and pair_type is not Tensor and pair_type is not torch.nn.Parameter and is_external_fake(pair)
    )
    if not _prepared_layout_supported(pair, norm_weight, norm_bias, projection_weight):
        return False
    if compiling or (
        external_fake and any(isinstance(size, torch.SymInt) for size in (*pair.shape, projection_weight.shape[0]))
    ):
        return True
    problem = _bind_problem(pair, projection_weight, input_precision)
    return SCHEDULES.supports(problem, cache=False) if external_fake else SCHEDULES.supports(problem)


def prepare_eager_norm_projection(
    pair: Tensor,
    norm_weight: Tensor,
    norm_bias: Tensor | None,
    projection_weight: Tensor,
    input_precision: str,
) -> PreparedNormProjection | None:
    if not _prepared_layout_supported(pair, norm_weight, norm_bias, projection_weight):
        return None
    return _resolve_execution_plans(pair.device, _bind_problem(pair, projection_weight, input_precision))


def resolve_norm_projection_precision(dtype: torch.dtype) -> str:
    return matmul_precision(dtype)


def require_norm_projection_precision(dtype: torch.dtype, expected: str) -> None:
    require_triton_dot_precision("norm_projection", dtype, None, expected)


def _flat_norm_projection_shape(pair: Tensor, *, packed: bool = False) -> tuple[int, ...]:
    if packed:
        return 1, prod(pair.shape[:-1]), 1, pair.shape[-1]
    return (prod(pair.shape[:-3]), *pair.shape[-3:])


def _norm_projection_output_shape(
    pair: Tensor, heads: int, output_layout: str, *, packed: bool = False
) -> tuple[int, ...]:
    if output_layout == "head_major" and not packed:
        return (*pair.shape[:-3], heads, *pair.shape[-3:-1])
    return (*pair.shape[:-1], heads)


def norm_projection_forward(
    pair: Tensor,
    norm_weight: Tensor,
    norm_bias: Tensor | None,
    projection_weight: Tensor,
    eps: float,
    output_layout: str,
    input_precision: str,
    plan: RowPlan | None = None,
    *,
    prepared_dtype: torch.dtype | None = None,
    packed: bool = False,
) -> Tensor:
    projection_channels = projection_weight.shape[0]
    projected_shape = _norm_projection_output_shape(pair, projection_channels, output_layout, packed=packed)
    if pair.numel() == 0 or projection_channels == 0:
        dtype = projection_weight.dtype if prepared_dtype is None else prepared_dtype
        allocate = empty_contiguous if 0 in projected_shape else torch.zeros
        return allocate(projected_shape, device=pair.device, dtype=dtype)
    # An absent bias uses an inert pointer guarded by its constexpr flag.
    with _projection_launch_context(pair.device):
        if prepared_dtype is not None:
            pair = pair.reshape(_flat_norm_projection_shape(pair, packed=packed)).contiguous()
            norm_weight = norm_weight.contiguous()
            norm_bias = None if norm_bias is None else norm_bias.contiguous()
            projection_weight = _cast_projection_weight(projection_weight, prepared_dtype).contiguous()
        pair = pair.resolve_neg()
        norm_weight = norm_weight.resolve_neg()
        norm_bias = None if norm_bias is None else norm_bias.resolve_neg()
        projection_weight = projection_weight.resolve_neg()
        has_norm_bias = norm_bias is not None
        norm_bias = norm_bias if norm_bias is not None else norm_weight
        batch, num_rows, num_columns, channels = pair.shape
        rows_per_batch = num_rows * num_columns
        rows = batch * rows_per_batch
        if plan is None:
            problem = _bind_problem(pair, projection_weight, input_precision)
            try:
                plan = _resolve_forward_plan(pair.device, problem)
            except ValueError as error:
                raise unsupported(
                    "norm_projection",
                    "pair and projection channel counts or row grid are outside the kernel's limits",
                    pair_shape=tuple(pair.shape),
                    projection_channels=projection_channels,
                ) from error
        projected = torch.empty(projected_shape, device=pair.device, dtype=projection_weight.dtype)
        launch_program_tiles(
            kernel._norm_projection_forward,
            plan.grid[0],
            pair.reshape(rows, channels),
            norm_weight,
            norm_bias,
            projection_weight,
            projected.reshape(rows, projection_channels),
            rows,
            rows_per_batch,
            channels,
            projection_channels,
            eps,
            has_norm_bias,
            output_layout,
            plan.block_rows,
            plan.block_pair_channels,
            plan.block_projection_channels,
            input_precision=plan.input_precision,
            num_warps=plan.num_warps,
            num_stages=plan.num_stages,
            grid_tail=plan.grid[1:],
        )
        return projected


def norm_projection_backward(
    upstream: Tensor,
    pair: Tensor,
    norm_weight: Tensor,
    norm_bias: Tensor | None,
    projection_weight: Tensor,
    eps: float,
    output_layout: str,
    input_precision: str,
    needs: tuple[bool, bool, bool, bool],
    prepared: PreparedNormProjection | None = None,
    *,
    prepared_dtype: torch.dtype | None = None,
    packed: bool = False,
    prepared_weight: Tensor | None = None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    need_pair, need_norm_weight, need_norm_bias, need_projection_weight = needs
    need_norm_bias = need_norm_bias and norm_bias is not None
    if pair.numel() == 0 or upstream.numel() == 0:

        def zero_gradient(value: Tensor | None, needed: bool) -> Tensor | None:
            if not needed or value is None:
                return None
            shape = value.shape if prepared_dtype is None else (1,) * value.ndim
            allocate = empty_contiguous if 0 in shape else torch.zeros
            return allocate(shape, device=value.device, dtype=value.dtype)

        grads = tuple(
            zero_gradient(value, needed)
            for value, needed in zip((pair, norm_weight, norm_bias, projection_weight), needs, strict=True)
        )
        return grads[0], grads[1], grads[2], grads[3]
    with _projection_launch_context(pair.device):
        pair_shape = pair.shape
        projection_dtype = projection_weight.dtype
        compute_dtype = projection_dtype if prepared_dtype is None else prepared_dtype
        if prepared_dtype is not None:
            pair = pair.reshape(_flat_norm_projection_shape(pair, packed=packed))
        if need_pair or need_norm_weight or need_projection_weight:
            pair = pair.resolve_neg().contiguous()
        if need_pair or need_projection_weight:
            norm_weight = norm_weight.resolve_neg().contiguous()
        if need_projection_weight and norm_bias is not None:
            norm_bias = norm_bias.resolve_neg().contiguous()
        if need_pair or need_norm_weight or need_norm_bias:
            if prepared_weight is None:
                prepared_weight = _cast_projection_weight(projection_weight, compute_dtype)
            projection_weight = prepared_weight.resolve_neg().contiguous()
        upstream, upstream_head_stride, upstream_negative = _prepare_projected_gradient(upstream, output_layout)
        parameter_rows = (
            int(need_norm_weight) + int(need_norm_bias) + (projection_weight.shape[0] if need_projection_weight else 0)
        )
        need_statistics = need_norm_weight or need_projection_weight
        has_norm_bias = norm_bias is not None
        rows = pair.shape[0] * pair.shape[1] * pair.shape[2]
        channels = pair.shape[-1]
        projection_channels = projection_weight.shape[0]
        rows_per_batch = pair.shape[1] * pair.shape[2]
        problem = _bind_problem(pair, projection_weight, input_precision, projection_dtype=compute_dtype)
        if prepared is None:
            input_plan, parameter_plan, reduction_plan = _resolve_backward_plans(pair.device, problem)
        else:
            input_plan = prepared.input_backward
            parameter_plan = prepared.parameter_backward
            reduction_plan = prepared.parameter_reduction
        # A bias-only VJP never dereferences the saved pair placeholder.
        pair_flat = pair.reshape(rows, channels) if need_pair or need_statistics else pair
        grad_pair = torch.empty_like(pair_flat) if need_pair else None
        statistics = (
            torch.empty((LAYER_NORM_STATE_FIELDS, rows), device=pair.device, dtype=torch.float32)
            if need_statistics
            else pair_flat
        )
        if need_statistics or grad_pair is not None:
            launch_program_tiles(
                kernel._norm_projection_backward_inputs,
                input_plan.grid[0],
                upstream,
                projection_weight,
                pair_flat if grad_pair is None else grad_pair,
                pair_flat,
                norm_weight,
                statistics,
                rows,
                rows_per_batch,
                channels,
                projection_channels,
                eps,
                output_layout,
                upstream_head_stride,
                upstream_negative,
                need_statistics,
                grad_pair is not None,
                input_plan.block_rows,
                input_plan.block_pair_channels,
                input_plan.block_projection_channels,
                input_precision=input_plan.input_precision,
                num_warps=input_plan.num_warps,
                num_stages=input_plan.num_stages,
                grid_tail=input_plan.grid[1:],
            )
        grad_norm_weight = torch.empty_like(norm_weight) if need_norm_weight else None
        grad_norm_bias = torch.empty_like(norm_bias) if need_norm_bias and norm_bias is not None else None
        # The writers round through the projection compute type before the final store.
        grad_projection_weight = (
            torch.empty(projection_weight.shape, device=pair.device, dtype=projection_dtype)
            if need_projection_weight
            else None
        )
        if parameter_rows:
            projection_compute_type = _PROJECTION_DTYPES[compute_dtype] if need_projection_weight else None
            partials = torch.empty(
                (parameter_plan.num_splits, parameter_rows, channels),
                device=pair.device,
                dtype=torch.float32,
            )
            kernel._norm_projection_parameter_backward.run(
                upstream,
                pair_flat,
                norm_weight,
                norm_weight if norm_bias is None else norm_bias,
                projection_weight,
                statistics,
                partials,
                rows,
                rows_per_batch,
                channels,
                projection_channels,
                parameter_plan.num_splits,
                has_norm_bias,
                output_layout,
                upstream_head_stride,
                upstream_negative,
                need_norm_weight,
                need_norm_bias,
                need_projection_weight,
                parameter_plan.block_rows,
                parameter_plan.block_pair_channels,
                parameter_plan.block_projection_channels,
                projection_compute_type,
                input_precision=parameter_plan.input_precision,
                num_warps=(
                    parameter_plan.affine_num_warps if need_norm_weight or need_norm_bias else parameter_plan.num_warps
                ),
                num_stages=parameter_plan.num_stages,
                grid=(
                    parameter_plan.grid
                    if need_projection_weight
                    else feature_grid(
                        parameter_plan.num_splits, _ceil_div(channels, parameter_plan.block_pair_channels)
                    )
                ),
                warmup=False,
            )
            _reduce_parameter_gradients(
                partials,
                norm_weight,
                projection_weight,
                grad_norm_weight,
                grad_norm_bias,
                grad_projection_weight,
                projection_compute_type,
                reduction_plan,
            )
        return (
            None if grad_pair is None else grad_pair.reshape(pair_shape),
            grad_norm_weight,
            grad_norm_bias,
            grad_projection_weight,
        )


def _supports_norm_projection_tensors(
    pair: Tensor,
    norm_weight: Tensor,
    norm_bias: Tensor | None,
    projection_weight: Tensor,
    input_precision: str,
    *,
    cache: bool = True,
) -> bool:
    if pair.dim() != 4:
        return False
    tensors = (norm_weight, projection_weight) if norm_bias is None else (norm_weight, norm_bias, projection_weight)
    return (
        pair.is_cuda
        and norm_weight.is_cuda
        and (norm_bias is None or norm_bias.is_cuda)
        and projection_weight.is_cuda
        and all(tensor.device == pair.device for tensor in tensors)
        and pair.is_contiguous()
        and norm_weight.is_contiguous()
        and (norm_bias is None or norm_bias.is_contiguous())
        and projection_weight.is_contiguous()
        and pair.shape[0] > 0
        and pair.shape[1] > 0
        and pair.shape[2] > 0
        and pair.shape[3] > 0
        and pair.dtype in STANDARD_FLOAT_DTYPES
        and norm_weight.dtype in (pair.dtype, torch.float32)
        and (norm_bias is None or norm_bias.dtype in (pair.dtype, torch.float32))
        and projection_weight.dtype in STANDARD_FLOAT_DTYPES
        and projection_weight.dim() == 2
        and projection_weight.shape[0] > 0
        and projection_weight.shape[1] == pair.shape[-1]
        and norm_weight.shape == (pair.shape[-1],)
        and (norm_bias is None or norm_bias.shape == (pair.shape[-1],))
        and (
            SCHEDULES.supports(_bind_problem(pair, projection_weight, input_precision))
            if cache
            else SCHEDULES.supports(_bind_problem(pair, projection_weight, input_precision), cache=False)
        )
    )


def _supports_norm_projection(
    pair: TensorMetadataKey,
    norm_weight: TensorMetadataKey,
    norm_bias: TensorMetadataKey | None,
    projection_weight: TensorMetadataKey,
    input_precision: str,
) -> bool:
    if len(pair.shape) != 4:
        return False
    tensors = (norm_weight, projection_weight) if norm_bias is None else (norm_weight, norm_bias, projection_weight)
    return (
        pair.device.type == "cuda"
        and all(tensor.device.type == "cuda" and tensor.device == pair.device for tensor in tensors)
        and pair.contiguous
        and norm_weight.contiguous
        and (norm_bias is None or norm_bias.contiguous)
        and projection_weight.contiguous
        and all(dimension > 0 for dimension in pair.shape)
        and pair.dtype in STANDARD_FLOAT_DTYPES
        and norm_weight.dtype in (pair.dtype, torch.float32)
        and (norm_bias is None or norm_bias.dtype in (pair.dtype, torch.float32))
        and projection_weight.dtype in STANDARD_FLOAT_DTYPES
        and len(projection_weight.shape) == 2
        and projection_weight.shape[0] > 0
        and projection_weight.shape[1] == pair.shape[-1]
        and norm_weight.shape == (pair.shape[-1],)
        and (norm_bias is None or norm_bias.shape == (pair.shape[-1],))
        and SCHEDULES.supports(
            NormProjectionProblem(
                num_rows=pair.shape[0] * pair.shape[1] * pair.shape[2],
                pair_channels=pair.shape[-1],
                projection_channels=projection_weight.shape[0],
                projection_dtype=projection_weight.dtype,
                input_precision=input_precision,
            )
        )
    )


@lru_cache(maxsize=1024)
def _cached_supports_norm_projection(
    pair: TensorMetadataKey,
    norm_weight: TensorMetadataKey,
    norm_bias: TensorMetadataKey | None,
    projection_weight: TensorMetadataKey,
    input_precision: str,
) -> bool:
    return _supports_norm_projection(pair, norm_weight, norm_bias, projection_weight, input_precision)


def _bind_problem(
    pair: Tensor,
    projection_weight: Tensor,
    input_precision: str,
    *,
    projection_dtype: torch.dtype | None = None,
) -> NormProjectionProblem:
    return NormProjectionProblem(
        num_rows=pair.shape[0] * pair.shape[1] * pair.shape[2],
        pair_channels=pair.shape[-1],
        projection_channels=projection_weight.shape[0],
        projection_dtype=projection_weight.dtype if projection_dtype is None else projection_dtype,
        input_precision=input_precision,
    )


def _prepared_layout_supported(
    pair: Tensor,
    norm_weight: Tensor,
    norm_bias: Tensor | None,
    projection_weight: Tensor,
) -> bool:
    return (
        pair.is_cuda
        and pair.is_contiguous()
        and norm_weight.is_contiguous()
        and (norm_bias is None or norm_bias.is_contiguous())
        and projection_weight.is_contiguous()
    )


@contextmanager
def _projection_launch_context(device: torch.device) -> Iterator[None]:
    with cuda_device_context(device):
        try:
            yield
        except OutOfResources as error:
            raise unsupported("norm_projection", str(error)) from error


def _cast_projection_weight(value: Tensor, dtype: torch.dtype) -> Tensor:
    if value.dtype != dtype and (not value.is_contiguous() or value.is_neg()):
        return copy_cuda_operand(value, dtype)
    return value.to(dtype)


def _prepare_projected_gradient(upstream: Tensor, output_layout: str) -> tuple[Tensor, int | None, bool]:
    if upstream.is_contiguous():
        return upstream.resolve_neg(), None, False
    head_axis = upstream.ndim - (3 if output_layout == "head_major" else 1)
    strides = upstream.stride()
    if all(
        axis == head_axis or size == 1 or stride == 0
        for axis, (size, stride) in enumerate(zip(upstream.shape, strides, strict=True))
    ):
        return upstream, strides[head_axis], upstream.is_neg()
    return upstream.contiguous().resolve_neg(), None, False


def _reduce_parameter_gradients(
    partials: Tensor,
    norm_weight: Tensor,
    projection_weight: Tensor,
    grad_norm_weight: Tensor | None,
    grad_norm_bias: Tensor | None,
    grad_projection_weight: Tensor | None,
    projection_compute_type: tl.dtype | None,
    plan: ParameterReductionPlan,
) -> None:
    channels = projection_weight.shape[1]
    projection_channels = projection_weight.shape[0]
    columns = partials.shape[1] * channels
    block_splits = min(plan.block_splits, max(1, _next_power_of_two(partials.shape[0])))
    block_columns = plan.block_columns * (plan.block_splits // block_splits)
    launch_program_tiles(
        kernel._norm_projection_reduce,
        _ceil_div(columns, block_columns),
        partials,
        norm_weight if grad_norm_weight is None else grad_norm_weight,
        norm_weight if grad_norm_bias is None else grad_norm_bias,
        projection_weight if grad_projection_weight is None else grad_projection_weight,
        partials.shape[0],
        channels,
        projection_channels,
        grad_norm_weight is not None,
        grad_norm_bias is not None,
        grad_projection_weight is not None,
        block_columns,
        block_splits,
        projection_compute_type,
        num_warps=plan.num_warps,
        num_stages=plan.num_stages,
    )


@lru_cache(maxsize=1024)
def _resolve_forward_plan(device: torch.device, problem: NormProjectionProblem) -> RowPlan:
    phases = (NormProjectionPhase.FORWARD,)
    target = cuda_device_caps_if_needed(device, SCHEDULES.target_changes_plan(problem, phases))
    return SCHEDULES.resolve_row(problem, NormProjectionPhase.FORWARD, target=target)


@lru_cache(maxsize=1024)
def _resolve_backward_plans(
    device: torch.device,
    problem: NormProjectionProblem,
) -> tuple[RowPlan, ParameterBackwardPlan, ParameterReductionPlan]:
    phases = (
        NormProjectionPhase.INPUT_BACKWARD,
        NormProjectionPhase.PARAMETER_BACKWARD,
        NormProjectionPhase.PARAMETER_REDUCTION,
    )
    target = cuda_device_caps_if_needed(device, SCHEDULES.target_changes_plan(problem, phases))
    return (
        SCHEDULES.resolve_row(problem, NormProjectionPhase.INPUT_BACKWARD, target=target),
        SCHEDULES.resolve_parameter_backward(problem, target=target),
        SCHEDULES.resolve_parameter_reduction(problem, target=target),
    )


@lru_cache(maxsize=1024)
def _resolve_execution_plans(
    device: torch.device,
    problem: NormProjectionProblem,
) -> PreparedNormProjection | None:
    if not SCHEDULES.supports(problem):
        return None
    phases = (
        NormProjectionPhase.FORWARD,
        NormProjectionPhase.INPUT_BACKWARD,
        NormProjectionPhase.PARAMETER_BACKWARD,
        NormProjectionPhase.PARAMETER_REDUCTION,
    )
    target = cuda_device_caps_if_needed(device, SCHEDULES.target_changes_plan(problem, phases))
    return PreparedNormProjection(
        forward=SCHEDULES.resolve_row(problem, NormProjectionPhase.FORWARD, target=target),
        input_backward=SCHEDULES.resolve_row(problem, NormProjectionPhase.INPUT_BACKWARD, target=target),
        parameter_backward=SCHEDULES.resolve_parameter_backward(problem, target=target),
        parameter_reduction=SCHEDULES.resolve_parameter_reduction(problem, target=target),
    )
