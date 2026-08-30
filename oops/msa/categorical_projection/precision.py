# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch

from oops.core import TargetDescriptor
from oops.runtime import (
    captured_native_matmul_precision_state,
    native_matmul_fp16_accumulation_enabled,
    require_native_matmul_precision_state,
    supported_triton_dot_precision,
    triton_dot_precision,
    triton_matmul_domain,
)


def _resolve_categorical_msa_projection_native_matmul_state(dtype: torch.dtype) -> int:
    return captured_native_matmul_precision_state(triton_matmul_domain(dtype))


def _require_categorical_msa_projection_native_matmul_state(expected: int) -> None:
    require_native_matmul_precision_state("categorical_msa_projection", expected)


def _resolve_categorical_msa_projection_dot_precision(
    dtype: torch.dtype,
    native_matmul_state: int,
    target: TargetDescriptor,
) -> tuple[str, bool]:
    precision = supported_triton_dot_precision(triton_dot_precision(dtype, None, native_matmul_state), target)
    fp16_acc = dtype is torch.float16 and native_matmul_fp16_accumulation_enabled(native_matmul_state)
    return precision, fp16_acc
