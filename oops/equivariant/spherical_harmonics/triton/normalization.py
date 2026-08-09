# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _clamped_direction(x, y, z, eps: tl.constexpr, DOUBLE: tl.constexpr = False):
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    x = x.to(work)
    y = y.to(work)
    z = z.to(work)
    epsilon = tl.full((), eps, work)
    one = tl.full((), 1.0, work)
    norm = tl.sqrt(x * x + y * y + z * z)
    above_clamp = norm >= epsilon
    inverse_length = one / tl.maximum(norm, epsilon)
    return (
        (x * inverse_length).to(work),
        (y * inverse_length).to(work),
        (z * inverse_length).to(work),
        inverse_length,
        above_clamp,
    )
