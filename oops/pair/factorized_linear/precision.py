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
    STANDARD_FLOAT_DTYPES,
    captured_native_matmul_precision_state,
    cuda_autocast_target_dtype,
    is_tracing,
    require_native_matmul_precision_state,
    triton_dot_precision,
    triton_matmul_domain,
    unsupported,
)


def _factorized_linear_prepared_dtype(operands: tuple[Tensor, ...]) -> torch.dtype:
    amp_dtype = cuda_autocast_target_dtype(operands[0])
    pair_dtype, token_dtype, weight_dtype, *bias_dtypes = (
        amp_dtype if amp_dtype is not None and value.dtype in STANDARD_FLOAT_DTYPES else value.dtype
        for value in operands
    )
    if pair_dtype not in STANDARD_FLOAT_DTYPES or any(
        dtype != pair_dtype for dtype in (token_dtype, weight_dtype, *bias_dtypes)
    ):
        raise unsupported(
            "factorized_linear",
            "requires float16/bfloat16/float32 operands sharing one prepared dtype",
            pair_dtype=pair_dtype,
            token_dtype=token_dtype,
            weight_dtype=weight_dtype,
            bias_dtype=bias_dtypes[0] if bias_dtypes else None,
        )
    return pair_dtype


def _prepare_factorized_linear_operand(value: Tensor, dtype: torch.dtype | None) -> Tensor:
    if dtype is not None and value.dtype != dtype:
        return value.to(dtype=dtype, memory_format=torch.contiguous_format)
    return value.contiguous()


def _defer_factorized_layout(pair: Tensor) -> bool:
    # Keep negative-view packing inside the signed-aware CUDA custom call.
    return pair.is_cuda and is_tracing(pair)


def _resolve_factorized_linear_precisions(dtype: torch.dtype) -> tuple[str, int]:
    native_matmul_state = captured_native_matmul_precision_state(triton_matmul_domain(dtype))
    return (
        triton_dot_precision(dtype, None, native_matmul_state),
        native_matmul_state,
    )


def _require_factorized_linear_native_matmul_state(expected: int) -> None:
    require_native_matmul_precision_state("factorized_linear", expected)


def _pair_weight(weight: Tensor, pair_prefix_size: int, right_end: int) -> Tensor:
    if pair_prefix_size == 0:
        return weight[:, right_end:]
    if right_end == weight.shape[1]:
        return weight[:, :pair_prefix_size]
    return torch.cat((weight[:, :pair_prefix_size], weight[:, right_end:]), dim=-1)
