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

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _signed_sigmoid_decay(logit):
    # Keep both the polarity and square root of the tail in one scalar.
    if logit.dtype == tl.float32:
        exponent = -0.7213475204444817 * tl.abs(logit)
        # Compute subnormal decays through a normal exp2 intermediate.
        subnormal = exponent < -126.0
        decay = tl.exp2(exponent + tl.where(subnormal, 64.0, 0.0)) * tl.where(subnormal, 2.0**-64, 1.0)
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
