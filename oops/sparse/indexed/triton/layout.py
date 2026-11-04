# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import triton
import triton.language as tl
from torch import Tensor


def _feature_layout(values: Tensor | None) -> tuple[tuple[int, ...], tuple[int, ...], bool] | None:
    if values is None or (values.is_contiguous() and not values.is_neg()):
        return None
    return tuple(values.shape[1:]), tuple(values.stride()), values.is_neg()


@triton.jit
def _feature_offset(feature, SHAPE: tl.constexpr, STRIDES: tl.constexpr):
    offset = tl.full(feature.shape, 0, tl.int64)
    for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
        offset += (feature % SHAPE[axis]) * STRIDES[axis + 1]
        feature //= SHAPE[axis]
    return offset
