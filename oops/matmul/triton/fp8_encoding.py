# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

import triton
import triton.language as tl

from oops.core.triton import maximum_nan


@triton.jit
def fp8_scale(magnitude, MAX_VALUE: tl.constexpr, TINY: tl.constexpr):
    scale = maximum_nan(magnitude * (1.0 / MAX_VALUE), TINY)
    return tl.where(magnitude == 0.0, 1.0, scale)


@triton.jit
def encode_fp8(values, scale, MAX_VALUE: tl.constexpr):
    scaled = values.to(tl.float32) / scale
    return tl.where(scaled > MAX_VALUE, MAX_VALUE, tl.where(scaled < -MAX_VALUE, -MAX_VALUE, scaled))
