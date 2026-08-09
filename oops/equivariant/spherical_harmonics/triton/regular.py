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

from oops.core.triton import negate_float_bits


@triton.jit
def _load_signed(pointer, mask, negative: tl.constexpr):
    value = tl.load(pointer, mask, other=0.0)
    if negative:
        value = tl.where(mask, negate_float_bits(value), value)
    return value


@triton.jit
def _diagonal(previous, x, z, order, differentiate: tl.constexpr, DOUBLE: tl.constexpr = False):
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    m = tl.cast(order, work)
    one = tl.full((), 1.0, work)
    two = tl.full((), 2.0, work)
    sqrt3 = tl.full((), 1.7320508075688772, work)
    scale = tl.where(order == 1, sqrt3, tl.sqrt((two * m + one) / (two * m)))
    real, imag, real_x, real_z, imag_x, imag_z = previous
    next_real = scale * (z * real - x * imag)
    next_imag = scale * (x * real + z * imag)
    if differentiate:
        real_x, real_z, imag_x, imag_z = (
            scale * (z * real_x - x * imag_x - imag),
            scale * (z * real_z - x * imag_z + real),
            scale * (x * real_x + z * imag_x + real),
            scale * (x * real_z + z * imag_z + imag),
        )
    return next_real, next_imag, real_x, real_z, imag_x, imag_z


@triton.jit
def _advance(
    current, previous, x, y, z, radius_squared, degree, order, differentiate: tl.constexpr, DOUBLE: tl.constexpr = False
):
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    one = tl.full((), 1.0, work)
    two = tl.full((), 2.0, work)
    three = tl.full((), 3.0, work)
    twice_degree = two * tl.cast(degree, work)
    first = tl.cast(degree - order, work)
    second = tl.cast(degree + order, work)
    denominator = first * second
    # Integral normalization is folded into the three-term Legendre recurrence.
    scale = twice_degree + one
    linear = tl.sqrt(scale * (twice_degree - one) / denominator)
    quadratic = tl.sqrt(scale * (first - one) * (second - one) / ((twice_degree - three) * denominator))
    a, b = linear * y, quadratic * radius_squared
    values = ()  # type: tuple[tl.tensor, ...]
    for component in tl.static_range(len(current)):
        values += (a * current[component] - b * previous[component],)
    if differentiate:
        h_real, h_imag, real_x, real_y, real_z, imag_x, imag_y, imag_z = values
        twice_quadratic = two * quadratic
        x_factor, y_factor, z_factor = (twice_quadratic * x, twice_quadratic * y, twice_quadratic * z)
        values = (
            h_real,
            h_imag,
            real_x - x_factor * previous[0],
            real_y + linear * current[0] - y_factor * previous[0],
            real_z - z_factor * previous[0],
            imag_x - x_factor * previous[1],
            imag_y + linear * current[1] - y_factor * previous[1],
            imag_z - z_factor * previous[1],
        )
    return values


@triton.jit
def _regular_harmonics_tail(
    ptr,
    base,
    coefficient_stride,
    valid,
    x,
    y,
    z,
    lmax: tl.constexpr,
    normalization: tl.constexpr,
    differentiate: tl.constexpr,
    negate_seed: tl.constexpr = False,
    DOUBLE: tl.constexpr = False,
):
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    one = tl.full((), 1.0, work)
    two = tl.full((), 2.0, work)
    four_pi = tl.full((), 12.566370614359172, work)
    sqrt_four_pi = tl.full((), 3.5449077018110318, work)
    radius_squared = x * x + y * y + z * z
    zero = tl.full(x.shape, 0.0, work)
    initial = tl.full(x.shape, 0.28209479177387814, work)
    diagonal = (initial, zero, zero, zero, zero, zero)
    grad_x, grad_y, grad_z = zero, zero, zero
    for order in range(0, lmax + 1):
        if order > 0:
            diagonal = _diagonal(diagonal, x, z, order, differentiate, DOUBLE)
        real, imag, real_x, real_z, imag_x, imag_z = diagonal
        if differentiate:
            current = (real, imag, real_x, zero, real_z, imag_x, zero, imag_z)  # type: tuple[tl.tensor, ...]
            previous = (zero, zero, zero, zero, zero, zero, zero, zero)  # type: tuple[tl.tensor, ...]
        else:
            current = (real, imag)
            previous = (zero, zero)
        for degree in range(order, lmax + 1):
            if degree >= 3:
                center = tl.cast(degree, tl.int64) * (degree + 1)
                if normalization == 0:
                    scale = one
                elif normalization == 1:
                    scale = sqrt_four_pi
                else:
                    scale = tl.sqrt(four_pi / (two * tl.cast(degree, work) + one))
                positive = base + (center + order) * coefficient_stride
                negative = base + (center - order) * coefficient_stride
                if differentiate:
                    real_seed = scale * _load_signed(ptr + positive, valid, negate_seed).to(work)
                    imag_seed = scale * _load_signed(ptr + negative, valid & (order > 0), negate_seed).to(work)
                    grad_x += real_seed * current[2] + imag_seed * current[5]
                    grad_y += real_seed * current[3] + imag_seed * current[6]
                    grad_z += real_seed * current[4] + imag_seed * current[7]
                else:
                    tl.store(ptr + positive, scale * current[0], valid)
                    tl.store(ptr + negative, scale * current[1], valid & (order > 0))
            if degree < lmax:
                previous, current = current, _advance(
                    current, previous, x, y, z, radius_squared, degree + 1, order, differentiate, DOUBLE
                )
    return grad_x, grad_y, grad_z
