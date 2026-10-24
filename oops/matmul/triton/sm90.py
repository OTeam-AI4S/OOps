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
from triton.tools.tensor_descriptor import TensorDescriptor

from oops.core import TargetDescriptor, TargetSelector
from oops.runtime import HALF_DTYPES, INT32_MAX, unsupported

from .schedule import GroupedMMConfig

_WEIGHT_REDUCTION = 64
_WEIGHT_PIPELINE_STAGES = 3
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


def _tma_matrix_strides(value: Tensor) -> tuple[int, ...] | None:
    rows, channels = value.shape
    if value.is_neg() or value.data_ptr() % 16 != 0:
        return None
    strides = value.stride()
    if rows <= INT32_MAX and strides[1] == 1 and channels <= strides[0] < 1 << 39 and strides[0] % 8 == 0:
        return strides
    return None


def _can_build_weight_descriptor(weight: Tensor) -> bool:
    if weight.is_neg() or weight.data_ptr() % 16 != 0:
        return False
    groups, outputs, inputs = weight.shape
    if any(size <= 0 or size > INT32_MAX for size in (groups, outputs, inputs)):
        return False
    if weight.stride(1) == 1 and weight.stride(2) >= outputs:
        shape = (groups, inputs, outputs)
        strides = (weight.stride(0), weight.stride(2), 1)
    elif weight.stride(2) == 1 and weight.stride(1) >= inputs:
        shape = (groups, outputs, inputs)
        strides = (weight.stride(0), weight.stride(1), 1)
    else:
        return False
    if any(stride * weight.element_size() % 16 for stride in strides[:-1]):
        return False
    if any(stride * weight.element_size() >= 1 << 40 for stride in strides[:-1]):
        return False
    return not (groups > 1 and strides[0] < shape[1] * strides[1])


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
    if _tma_matrix_strides(input) is None:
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
        and _tma_matrix_strides(input) is not None
        and _tma_matrix_strides(upstream) is not None
    )


def _uses_weight_tiles(config: GroupedMMConfig) -> bool:
    return config.weight_block_outputs >= 64


def _weight_tile(
    input: Tensor, upstream: Tensor, config: GroupedMMConfig
) -> tuple[int, int, tuple[TensorDescriptor, TensorDescriptor]]:
    return (
        _WEIGHT_REDUCTION,
        _WEIGHT_PIPELINE_STAGES,
        (
            TensorDescriptor.from_tensor(upstream, [_WEIGHT_REDUCTION, config.weight_block_outputs]),
            TensorDescriptor.from_tensor(input, [_WEIGHT_REDUCTION, config.weight_block_inputs]),
        ),
    )


def grouped_input_descriptor(input: Tensor, block_rows: int, block_columns: int) -> TensorDescriptor:
    if input.dim() != 2 or not _supports_tma_dtype(input.dtype) or _tma_matrix_strides(input) is None:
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
