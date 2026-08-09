# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
from torch import Tensor

from oops.runtime import (
    NativeMatmulDomain,
    captured_native_matmul_precision_state,
    require_native_matmul_precision_state,
    triton_matmul_domain,
)

_OUTER_PRODUCT_MEAN_NATIVE_BASE_DOMAINS = int(NativeMatmulDomain.FP32)


def _native_matmul_state(*dtypes: torch.dtype) -> int:
    domains = _OUTER_PRODUCT_MEAN_NATIVE_BASE_DOMAINS
    for dtype in dtypes:
        domains |= int(triton_matmul_domain(dtype))
    return captured_native_matmul_precision_state(domains)


def _require_native_matmul_state(expected: int) -> None:
    require_native_matmul_precision_state("outer_product_mean", expected)


def _compact_pair_count(count: Tensor) -> Tensor:
    if count.numel() and all(
        extent == 1 or stride == 0 for extent, stride in zip(count.shape, count.stride(), strict=True)
    ):
        return count.as_strided((1,), (0,))
    return count


def _accumulate_projection_gradient(total: Tensor | None, contribution: Tensor) -> Tensor:
    return contribution if total is None else total.add_(contribution)
