# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _signed_sigmoid_decay(logit):
    # Keep both the polarity and square root of the tail in one scalar.
    if logit.dtype == tl.float32:
        decay = tl.exp2(-0.7213475204444817 * tl.abs(logit))
    else:
        decay = libdevice.exp(-0.5 * tl.abs(logit))
    return libdevice.copysign(decay, logit)


@triton.jit
def _sigmoid_decay_parts(signed_decay):
    signed_bits: tl.constexpr = tl.int64 if signed_decay.dtype == tl.float64 else tl.int32
    negative = signed_decay.to(signed_bits, bitcast=True) < 0
    decay = tl.abs(signed_decay)
    inverse = 1.0 / (1.0 + decay * decay)
    return decay, inverse, negative


@triton.jit
def _multiply_sigmoid(value, decay, inverse, negative):
    numerator = tl.where(negative, decay, 1.0)
    return (value * numerator) * (numerator * inverse)


@triton.jit
def _multiply_sigmoid_derivative(upstream, value, decay, inverse):
    factor = decay * inverse
    return (upstream * factor) * (value * factor)
