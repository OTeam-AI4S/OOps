# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _distance_norm(dx, dy, dz):
    dx = dx.to(tl.float32)
    dy = dy.to(tl.float32)
    dz = dz.to(tl.float32)
    return tl.sqrt(dx * dx + dy * dy + dz * dz)


@triton.jit
def _distance_terms(dx, dy, dz):
    return _distance_norm(dx, dy, dz)


@triton.jit
def _distance_vjp(dx, dy, dz, length, gradient):
    dx = dx.to(tl.float32)
    dy = dy.to(tl.float32)
    dz = dz.to(tl.float32)
    inv = tl.where(length > 0.0, gradient.to(tl.float32) / length.to(tl.float32), 0.0)
    return dx * inv, dy * inv, dz * inv
