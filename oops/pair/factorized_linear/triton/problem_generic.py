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

from collections.abc import Sequence
from functools import lru_cache
from math import prod

import torch
from torch import Tensor

from oops.runtime import (
    STANDARD_FLOAT_DTYPES,
    cuda_device_caps,
    is_compiling,
    is_external_fake,
    shared_memory_budget,
)

from .profiles import SCHEDULES, SEGMENTED_SCHEDULES
from .schedule import (
    FactorizedLinearPlan,
    FactorizedLinearProblem,
    SegmentedFactorizedLinearExecutionPlan,
    SegmentedFactorizedLinearPhase,
    SegmentedFactorizedLinearPlan,
    SegmentedFactorizedLinearProblem,
)

_PAIR_WEIGHT_LAYOUT_PREFIX = 0
_PAIR_WEIGHT_LAYOUT_SPLIT = 1
_PAIR_WEIGHT_LAYOUT_SUFFIX = 2

_FAKE_SHARED_MEMORY_BUDGET = 47 * 1024


def _pair_weight_layout_code(pair_prefix_size: int, pair_size: int) -> int:
    if pair_prefix_size == 0:
        return _PAIR_WEIGHT_LAYOUT_SUFFIX
    if pair_prefix_size == pair_size:
        return _PAIR_WEIGHT_LAYOUT_PREFIX
    return _PAIR_WEIGHT_LAYOUT_SPLIT


def _collapse_leading_layout(
    shape: Sequence[int],
    strides: Sequence[int],
) -> tuple[int, int, int, int, int, int, tuple[int, ...], tuple[int, ...]]:
    collapsed: list[tuple[int, int]] = []
    for size, stride in zip(shape, strides, strict=True):
        size_int, stride_int = int(size), int(stride)
        if size_int <= 1:
            continue
        if collapsed and collapsed[-1][1] == size_int * stride_int:
            prev_size, _ = collapsed[-1]
            collapsed[-1] = (prev_size * size_int, stride_int)
        else:
            collapsed.append((size_int, stride_int))
    rank = len(collapsed)
    if rank == 0:
        return 0, 1, 1, 0, 0, 0, (), ()
    if rank == 1:
        return 1, 1, 1, collapsed[0][1], 0, 0, (), ()
    if rank == 2:
        return 2, collapsed[1][0], 1, collapsed[0][1], collapsed[1][1], 0, (), ()
    if rank == 3:
        return (
            3,
            collapsed[1][0],
            collapsed[2][0],
            collapsed[0][1],
            collapsed[1][1],
            collapsed[2][1],
            (),
            (),
        )
    return (
        4,
        1,
        1,
        0,
        0,
        0,
        tuple(item[0] for item in collapsed),
        tuple(item[1] for item in collapsed),
    )


def _collapse_row_layout(
    tensor: Tensor,
) -> tuple[int, int, int, int, int, int, tuple[int, ...], tuple[int, ...], int, bool]:
    if tensor.is_contiguous():
        return 1, 1, 1, int(tensor.shape[-1]), 0, 0, (), (), 1, True
    rank_mode, d1, d2, s0, s1, s2, extra_shape, extra_strides = _collapse_leading_layout(
        tensor.shape[:-1],
        tensor.stride()[:-1],
    )
    col_stride = int(tensor.stride(-1))
    return rank_mode, d1, d2, s0, s1, s2, extra_shape, extra_strides, col_stride, col_stride == 1


def supports_factorized_linear(
    pair_features: Tensor,
    token_features: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    pair_prefix_size: int,
    input_precision: str,
) -> bool:
    if (
        is_compiling()
        or isinstance(pair_prefix_size, torch.SymInt)
        or any(
            isinstance(size, torch.SymInt)
            for tensor in (pair_features, token_features, weight)
            for size in tensor.shape
        )
    ):
        return (
            pair_features.is_cuda
            and pair_features.is_contiguous()
            and token_features.is_contiguous()
            and weight.is_contiguous()
            and (bias is None or bias.is_contiguous())
        )

    bound = _factorized_linear_problem(
        pair_features,
        token_features,
        weight,
        bias,
        pair_prefix_size,
        input_precision,
    )
    if bound is None:
        return False
    device, problem = bound
    if is_external_fake(pair_features):
        return SCHEDULES.supports(problem, _FAKE_SHARED_MEMORY_BUDGET)
    return _cached_factorized_plans(device, problem) is not None


def prepare_eager_factorized_linear(
    pair_features: Tensor,
    token_features: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    pair_prefix_size: int,
    input_precision: str,
) -> tuple[FactorizedLinearPlan, FactorizedLinearPlan] | None:
    bound = _factorized_linear_problem(
        pair_features,
        token_features,
        weight,
        bias,
        pair_prefix_size,
        input_precision,
    )
    if bound is None:
        return None
    device, problem = bound
    return _cached_factorized_plans(device, problem)


def supports_segmented_factorized_linear(
    pair_features: Tensor,
    token_features: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    token_offsets: Tensor,
    pair_offsets: Tensor,
    pair_prefix_size: int,
    input_precision: str,
    *,
    defer_layout: bool = False,
) -> bool:
    if (
        defer_layout
        or is_compiling()
        or any(
            isinstance(size, torch.SymInt)
            for size in (pair_features.numel(), token_features.numel(), weight.numel(), pair_prefix_size)
        )
    ):
        operands = (
            (pair_features, token_features, weight) if bias is None else (pair_features, token_features, weight, bias)
        )
        return all(value.is_cuda and (defer_layout or value.is_contiguous()) for value in operands) and all(
            offsets.is_cuda and offsets.is_contiguous() for offsets in (token_offsets, pair_offsets)
        )
    problem = _segmented_problem(
        pair_features,
        token_features,
        weight,
        bias,
        token_offsets,
        pair_offsets,
        pair_prefix_size,
        input_precision,
    )
    if problem is None:
        return False
    if is_external_fake(pair_features):
        budget = _FAKE_SHARED_MEMORY_BUDGET
    else:
        budget = shared_memory_budget(cuda_device_caps(pair_features.device))
    return all(
        SEGMENTED_SCHEDULES.supports(problem, phase, budget)
        for phase in (
            SegmentedFactorizedLinearPhase.TOKEN_PROJECTION,
            SegmentedFactorizedLinearPhase.PAIR_PROJECTION,
            SegmentedFactorizedLinearPhase.TOKEN_REDUCTION,
        )
    )


def prepare_eager_segmented_factorized_linear(
    pair_features: Tensor,
    token_features: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    token_offsets: Tensor,
    pair_offsets: Tensor,
    pair_prefix_size: int,
    input_precision: str,
) -> SegmentedFactorizedLinearExecutionPlan | None:
    problem = _segmented_problem(
        pair_features,
        token_features,
        weight,
        bias,
        token_offsets,
        pair_offsets,
        pair_prefix_size,
        input_precision,
    )
    if problem is None:
        return None
    target = cuda_device_caps(pair_features.device)
    budget = shared_memory_budget(target)
    try:
        token_plan = SEGMENTED_SCHEDULES.resolve(
            problem,
            SegmentedFactorizedLinearPhase.TOKEN_PROJECTION,
            budget,
            target=target,
        )
        pair_plan = SEGMENTED_SCHEDULES.resolve(
            problem,
            SegmentedFactorizedLinearPhase.PAIR_PROJECTION,
            budget,
            target=target,
        )
        return SegmentedFactorizedLinearExecutionPlan(
            problem=problem,
            token_projection=token_plan,
            pair_projection=pair_plan,
        )
    except ValueError:
        return None


def _is_2d_strided(tensor: Tensor) -> bool:
    return tensor.ndim == 2


def bind_segmented_problem(
    pair_features: Tensor,
    token_features: Tensor,
    weight: Tensor,
    token_offsets: Tensor,
    input_precision: str,
) -> SegmentedFactorizedLinearProblem:
    return SegmentedFactorizedLinearProblem(
        num_samples=token_offsets.shape[0] - 1,
        total_pair_rows=pair_features.shape[0] * prod(pair_features.shape[1:-1]),
        total_token_rows=token_features.shape[0] * prod(token_features.shape[1:-1]),
        pair_channels=pair_features.shape[-1],
        token_channels=token_features.shape[-1],
        output_channels=weight.shape[0],
        dtype=pair_features.dtype,
        input_precision=input_precision,
        groups=prod(pair_features.shape[1:-1]),
    )


def _factorized_linear_problem(
    pair_features: Tensor,
    token_features: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    pair_prefix_size: int,
    input_precision: str,
) -> tuple[torch.device, FactorizedLinearProblem] | None:
    if pair_features.dim() != 4 or token_features.dim() != 3 or weight.dim() != 2:
        return None
    dtype = pair_features.dtype
    device = pair_features.device
    batch, tokens, tokens_j, pair_size = pair_features.shape
    token_batch, token_tokens, token_size = token_features.shape
    channels, packed_size = weight.shape
    supported = (
        tokens == tokens_j
        and token_batch == batch
        and token_tokens == tokens
        and packed_size == pair_size + 2 * token_size
        and batch > 0
        and tokens > 0
        and channels > 0
        and 0 <= pair_prefix_size <= pair_size
        and dtype in STANDARD_FLOAT_DTYPES
        and token_features.dtype is dtype
        and weight.dtype is dtype
        and pair_features.is_cuda
        and token_features.is_cuda
        and weight.is_cuda
        and token_features.device == device
        and weight.device == device
        and pair_features.is_contiguous()
        and token_features.is_contiguous()
        and weight.is_contiguous()
        and (
            bias is None
            or (
                bias.dtype is dtype
                and bias.shape == (channels,)
                and bias.is_cuda
                and bias.device == device
                and bias.is_contiguous()
            )
        )
    )
    if not supported:
        return None
    problem = FactorizedLinearProblem(
        batch_size=batch,
        tokens=tokens,
        pair_channels=pair_size,
        token_channels=token_size,
        output_channels=channels,
        dtype=dtype,
        input_precision=input_precision,
    )
    return device, problem


def _bind_problem(
    pair_features: Tensor,
    token_features: Tensor,
    weight: Tensor,
    input_precision: str,
) -> FactorizedLinearProblem:
    return FactorizedLinearProblem(
        batch_size=pair_features.shape[0],
        tokens=pair_features.shape[1],
        pair_channels=pair_features.shape[-1],
        token_channels=token_features.shape[-1],
        output_channels=weight.shape[0],
        dtype=weight.dtype,
        input_precision=input_precision,
    )


def _resolve_factorized_plans(
    device: torch.device,
    problem: FactorizedLinearProblem,
) -> tuple[FactorizedLinearPlan, FactorizedLinearPlan] | None:
    target = cuda_device_caps(device)
    budget = shared_memory_budget(target)
    if not SCHEDULES.supports(problem, budget):
        return None
    return (
        SCHEDULES.resolve_token_projection(problem, budget, target=target),
        SCHEDULES.resolve_pair_projection(problem, budget, target=target),
    )


@lru_cache(maxsize=1024)
def _cached_factorized_plans(
    device: torch.device,
    problem: FactorizedLinearProblem,
) -> tuple[FactorizedLinearPlan, FactorizedLinearPlan] | None:
    return _resolve_factorized_plans(device, problem)


def _segmented_problem(
    pair_features: Tensor,
    token_features: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    token_offsets: Tensor,
    pair_offsets: Tensor,
    pair_prefix_size: int,
    input_precision: str,
) -> SegmentedFactorizedLinearProblem | None:
    if pair_features.dim() < 2 or token_features.dim() != pair_features.dim() or weight.dim() != 2:
        return None
    pair_size, token_size = pair_features.shape[-1], token_features.shape[-1]
    channels, packed_size = weight.shape
    device = pair_features.device
    supported = (
        channels > 0
        and packed_size == pair_size + 2 * token_size
        and pair_features.shape[1:-1] == token_features.shape[1:-1]
        and 0 <= pair_prefix_size <= pair_size
        and pair_features.dtype in STANDARD_FLOAT_DTYPES
        and token_features.dtype is pair_features.dtype
        and weight.dtype is pair_features.dtype
        and pair_features.is_cuda
        and token_features.is_cuda
        and weight.is_cuda
        and pair_features.device == token_features.device == weight.device
        and pair_features.is_contiguous()
        and token_features.is_contiguous()
        and weight.is_contiguous()
        and token_offsets.dim() == pair_offsets.dim() == 1
        and token_offsets.shape == pair_offsets.shape
        and token_offsets.shape[0] > 1
        and token_offsets.dtype is torch.int64
        and pair_offsets.dtype is torch.int64
        and token_offsets.device == pair_offsets.device == device
        and token_offsets.is_contiguous()
        and pair_offsets.is_contiguous()
        and (
            bias is None
            or (
                bias.shape == (channels,)
                and bias.dtype is pair_features.dtype
                and bias.device == device
                and bias.is_cuda
                and bias.is_contiguous()
            )
        )
    )
    if not supported:
        return None
    return bind_segmented_problem(pair_features, token_features, weight, token_offsets, input_precision)


def _require_problem(
    pair_features: Tensor,
    token_features: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    token_offsets: Tensor,
    pair_offsets: Tensor,
    pair_prefix_size: int,
    input_precision: str,
) -> SegmentedFactorizedLinearProblem:
    problem = _segmented_problem(
        pair_features,
        token_features,
        weight,
        bias,
        token_offsets,
        pair_offsets,
        pair_prefix_size,
        input_precision,
    )
    if problem is None:
        raise RuntimeError("segmented factorized-linear execution escaped public admission")
    return problem


def _resolve_plan(
    problem: SegmentedFactorizedLinearProblem,
    phase: SegmentedFactorizedLinearPhase,
    device: torch.device,
) -> SegmentedFactorizedLinearPlan:
    target = cuda_device_caps(device)
    return SEGMENTED_SCHEDULES.resolve(
        problem,
        phase,
        shared_memory_budget(target),
        target=target,
    )
