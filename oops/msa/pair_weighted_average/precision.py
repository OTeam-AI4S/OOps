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
from torch._prims_common import is_contiguous_or_false

from oops.runtime import (
    HALF_DTYPES,
    NativeMatmulDomain,
    captured_native_matmul_precision_state,
    copy_cuda_operand,
    require_native_matmul_precision_state,
    triton_dot_precision,
    triton_matmul_domain,
)

_PAIR_WEIGHTED_AVERAGE_NATIVE_BASE_DOMAINS = int(NativeMatmulDomain.FP32 | NativeMatmulDomain.TRITON_FP32)


def _native_autocast_dtype(dtype: torch.dtype, target: torch.dtype | None) -> torch.dtype:
    return target if target is not None and dtype.is_floating_point and dtype != torch.float64 else dtype


def _resolve_pair_weighted_average_precisions(dtype: torch.dtype) -> tuple[str, int]:
    domains = _PAIR_WEIGHTED_AVERAGE_NATIVE_BASE_DOMAINS | int(triton_matmul_domain(dtype))
    native_matmul_state = captured_native_matmul_precision_state(domains)
    return (
        triton_dot_precision(dtype, None, native_matmul_state),
        native_matmul_state,
    )


def _require_pair_weighted_average_native_matmul_state(expected: int) -> None:
    require_native_matmul_precision_state("pair_weighted_average", expected)


def _prepare_msa_norm_operand(value: Tensor, dtype: torch.dtype, tracing: bool) -> Tensor:
    prepared_dtype = value.dtype if value.dtype in (dtype, torch.float32) else torch.float32
    if tracing:
        return (
            value
            if prepared_dtype == value.dtype and is_contiguous_or_false(value)
            else copy_cuda_operand(value, prepared_dtype)
        )
    return (value if prepared_dtype == value.dtype else value.float()).contiguous()


def _prepare_pair_norm_affine(weight: Tensor, bias: Tensor, *, tracing: bool = False) -> tuple[Tensor, Tensor]:
    if not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") not in HALF_DTYPES:
        return weight, bias
    if tracing:
        return (
            copy_cuda_operand(weight, torch.float32) if weight.dtype in HALF_DTYPES else weight,
            copy_cuda_operand(bias, torch.float32) if bias.dtype in HALF_DTYPES else bias,
        )
    return (
        weight.float() if weight.dtype in HALF_DTYPES else weight,
        bias.float() if bias.dtype in HALF_DTYPES else bias,
    )
