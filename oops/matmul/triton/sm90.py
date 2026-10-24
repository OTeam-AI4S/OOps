# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
from torch import Tensor
from triton.tools.tensor_descriptor import TensorDescriptor

from oops.core import TargetDescriptor, TargetSelector
from oops.runtime import HALF_DTYPES, INT32_MAX, unsupported
from oops.runtime.cuda import can_map_tma_matrix

from .profiles.sm90 import TMA_DIRECT_WEIGHT
from .schedule import GroupedMMConfig, GroupedMMWeightPlan

_TARGET = TargetSelector(backend="cuda", architectures=("sm90",))

type ProjectionDescriptors = tuple[
    TensorDescriptor,
    TensorDescriptor,
    TensorDescriptor | None,
    bool,
    bool,
]


def _supports_target(target: TargetDescriptor) -> bool:
    return _TARGET.matches(target)


def _supports_tma_dtype(dtype: torch.dtype) -> bool:
    return dtype in HALF_DTYPES


def _supports_tma_channels(channels: int) -> bool:
    return 0 < channels <= INT32_MAX and channels % 8 == 0


def _supports_tma_shape(rows: int, inputs: int, outputs: int) -> bool:
    return 0 < rows <= INT32_MAX and _supports_tma_channels(inputs) and _supports_tma_channels(outputs)


def _can_build_weight_descriptor(weight: Tensor) -> bool:
    return can_map_tma_matrix(weight.mT if weight.stride(1) == 1 else weight)


def _projection_descriptors(
    target: TargetDescriptor,
    input: Tensor,
    weight: Tensor,
    weight_tail: Tensor | None,
    config: GroupedMMConfig,
) -> ProjectionDescriptors | None:
    if not (_supports_target(target) and _supports_tma_dtype(input.dtype) and input.dtype == weight.dtype):
        return None
    rows, inputs = input.shape
    groups, outputs, weight_inputs = weight.shape
    if not (_supports_tma_shape(rows, inputs, outputs) and 0 < groups <= INT32_MAX):
        return None
    if not can_map_tma_matrix(input):
        return None
    if weight_tail is not None:
        half = inputs // 2
        if (
            weight_tail.dtype != input.dtype
            or weight_inputs != half
            or weight_tail.shape != (groups, outputs, half)
            or half % config.block_inputs != 0
            or not _supports_tma_channels(half)
        ):
            return None
        if not (_can_build_weight_descriptor(weight) and _can_build_weight_descriptor(weight_tail)):
            return None
        input_desc = grouped_input_descriptor(input, config.block_rows, config.block_inputs)
        weight_desc, weight_transposed = grouped_weight_descriptor(weight, config.block_outputs, config.block_inputs)
        tail_desc, tail_transposed = grouped_weight_descriptor(weight_tail, config.block_outputs, config.block_inputs)
        return input_desc, weight_desc, tail_desc, weight_transposed, tail_transposed
    if not _can_build_weight_descriptor(weight):
        return None
    input_desc = grouped_input_descriptor(input, config.block_rows, config.block_inputs)
    weight_desc, weight_transposed = grouped_weight_descriptor(weight, config.block_outputs, config.block_inputs)
    return input_desc, weight_desc, None, weight_transposed, False


def _supports_weight_tiles(target: TargetDescriptor, input: Tensor, upstream: Tensor) -> bool:
    return (
        _supports_target(target)
        and target.resources.multiprocessor_count is not None
        and _supports_tma_dtype(input.dtype)
        and input.dtype == upstream.dtype
        and _supports_tma_shape(input.shape[0], input.shape[1], upstream.shape[1])
        and can_map_tma_matrix(input)
        and can_map_tma_matrix(upstream)
    )


def _uses_weight_tiles(config: GroupedMMConfig) -> bool:
    return config.weight_block_outputs >= 64


def _weight_tile(
    input: Tensor, upstream: Tensor, plan: GroupedMMWeightPlan
) -> tuple[int, int, tuple[TensorDescriptor, TensorDescriptor]]:
    config = plan.config
    # Shorter reduction tiles limit the masked tail when no row splits are needed.
    rows, stages = TMA_DIRECT_WEIGHT if plan.target_splits == 1 else (config.reduction_rows, config.num_stages)
    return (
        rows,
        stages,
        (
            TensorDescriptor.from_tensor(upstream, [rows, config.weight_block_outputs]),
            TensorDescriptor.from_tensor(input, [rows, config.weight_block_inputs]),
        ),
    )


def grouped_input_descriptor(input: Tensor, block_rows: int, block_columns: int) -> TensorDescriptor:
    if input.dim() != 2 or not _supports_tma_dtype(input.dtype) or not can_map_tma_matrix(input):
        raise unsupported("grouped_mm", "requires a 16-byte aligned FP16/BF16 row-major matrix")
    if input.shape[0] <= 0 or not 0 < input.shape[1] <= INT32_MAX or input.shape[1] % 8:
        raise unsupported("grouped_mm", "TMA requires nonempty matrices with an aligned int32 channel extent")
    return TensorDescriptor.from_tensor(input, [block_rows, block_columns])


def grouped_weight_descriptor(
    weight: Tensor, block_columns: int, block_reduction: int
) -> tuple[TensorDescriptor, bool]:
    groups, outputs, inputs = weight.shape
    transposed = weight.stride(1) == 1 and weight.stride(2) >= outputs
    if transposed:
        shape = [groups, inputs, outputs]
        strides = [weight.stride(0), weight.stride(2), 1]
        block = [1, block_reduction, block_columns]
    elif weight.stride(2) == 1 and weight.stride(1) >= inputs:
        shape = [groups, outputs, inputs]
        strides = [weight.stride(0), weight.stride(1), 1]
        block = [1, block_columns, block_reduction]
    else:
        raise unsupported("grouped_mm", "requires aligned row-major or transposed row-major weights")
    if not _can_build_weight_descriptor(weight):
        raise unsupported("grouped_mm", "weight leading strides must be nonoverlapping and 16-byte aligned")
    return TensorDescriptor(weight, shape, strides, block), transposed
