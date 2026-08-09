# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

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
def _diagonal(previous, x, z, order, differentiate: tl.constexpr, DOUBLE: tl.constexpr = False, direction=None):
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    m = tl.cast(order, work)
    one = tl.full((), 1.0, work)
    two = tl.full((), 2.0, work)
    sqrt3 = tl.full((), 1.7320508075688772, work)
    scale = tl.where(order == 1, sqrt3, tl.sqrt((two * m + one) / (two * m)))
    real, imag, real_x, real_z, imag_x, imag_z = previous[:6]
    next_real = scale * (z * real - x * imag)
    next_imag = scale * (x * real + z * imag)
    if differentiate:
        real_x, real_z, imag_x, imag_z = (
            scale * (z * real_x - x * imag_x - imag),
            scale * (z * real_z - x * imag_z + real),
            scale * (x * real_x + z * imag_x + real),
            scale * (x * real_z + z * imag_z + imag),
        )
    result = (next_real, next_imag, real_x, real_z, imag_x, imag_z)  # type: tuple[tl.tensor, ...]
    if direction is not None:
        # The order-m diagonal is proportional to (z + ix)^m. Its partials
        # are m times the previous diagonal, up to the normalization scale.
        dr = m * scale * (direction[0] * previous[2] + direction[2] * previous[3])
        di = m * scale * (direction[0] * previous[4] + direction[2] * previous[5])
        result += (-di, dr, dr, di)
    return result


@triton.jit
def _dot3(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@triton.jit
def _advance(
    current,
    previous,
    x,
    y,
    z,
    radius_squared,
    degree,
    order,
    differentiate: tl.constexpr,
    DOUBLE: tl.constexpr = False,
    direction=None,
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
        h_real, h_imag, real_x, real_y, real_z, imag_x, imag_y, imag_z = values[:8]
        twice_quadratic = two * quadratic
        x_factor, y_factor, z_factor = (twice_quadratic * x, twice_quadratic * y, twice_quadratic * z)
        gradients = (
            h_real,
            h_imag,
            real_x - x_factor * previous[0],
            real_y + linear * current[0] - y_factor * previous[0],
            real_z - z_factor * previous[0],
            imag_x - x_factor * previous[1],
            imag_y + linear * current[1] - y_factor * previous[1],
            imag_z - z_factor * previous[1],
        )  # type: tuple[tl.tensor, ...]
        if direction is not None:
            # Differentiate a * grad(current) - b * grad(previous) and
            # current * grad(a) - previous * grad(b) along the same vector.
            point = x, y, z
            da = linear * direction[1]
            db = twice_quadratic * _dot3(point, direction)
            for part in tl.static_range(2):
                g = current[2 + 3 * part : 5 + 3 * part]
                prev_g = previous[2 + 3 * part : 5 + 3 * part]
                dc = _dot3(g, direction)
                dp = _dot3(prev_g, direction)
                for axis in tl.static_range(3):
                    change = values[8 + 3 * part + axis] + da * g[axis] - db * prev_g[axis]
                    if axis == 1:
                        change += linear * dc
                    change -= twice_quadratic * (direction[axis] * previous[part] + point[axis] * dp)
                    gradients += (change,)
        values = gradients
    return values


@triton.jit
def _degree_scale(degree, normalization: tl.constexpr, DOUBLE: tl.constexpr):
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    one = tl.full((), 1.0, work)
    if normalization == 0:
        return one
    if normalization == 1:
        return tl.full((), 3.5449077018110318, work)
    two = tl.full((), 2.0, work)
    four_pi = tl.full((), 12.566370614359172, work)
    return tl.sqrt(four_pi / (two * tl.cast(degree, work) + one))


@triton.jit
def _regular_harmonics_tile(x, y, z, last: tl.constexpr, normalization: tl.constexpr, DOUBLE: tl.constexpr):
    # Keep two consecutive bands of the Legendre recurrence in registers, in output order.
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    zero = tl.full(x.shape, 0.0, work)
    initial = tl.full(x.shape, 0.28209479177387814, work)
    radius_squared = x * x + y * y + z * z
    diagonal = (initial, zero, zero, zero, zero, zero)
    previous = ()  # type: tuple[tl.tensor, ...]
    current = (initial,)  # type: tuple[tl.tensor, ...]
    result = ()  # type: tuple[tl.tensor, ...]
    for degree in tl.static_range(1, last + 1):
        diagonal = _diagonal(diagonal, x, z, degree, False, DOUBLE)
        band = (diagonal[1],)  # type: tuple[tl.tensor, ...]
        for index in tl.static_range(2 * degree - 1):
            lag = previous[index - 1] if index > 0 and index < 2 * degree - 2 else zero
            order = tl.abs(index + 1 - degree)
            band += _advance((current[index],), (lag,), x, y, z, radius_squared, degree, order, False, DOUBLE)
        band += (diagonal[0],)
        if degree >= 3:
            scale = _degree_scale(degree, normalization, DOUBLE)
            for index in tl.static_range(2 * degree + 1):
                result += (scale * band[index],)
        previous, current = current, band
    return result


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
    first_degree: tl.constexpr = 3,
    direction=None,
    grad_seed=None,
    output_base=None,
):
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    radius_squared = x * x + y * y + z * z
    zero = tl.full(x.shape, 0.0, work)
    initial = tl.full(x.shape, 0.28209479177387814, work)
    diagonal = (initial, zero, zero, zero, zero, zero)  # type: tuple[tl.tensor, ...]
    grad_x, grad_y, grad_z = zero, zero, zero
    if direction is not None:
        diagonal += (zero, zero, zero, zero)
        hx, hy, hz = zero, zero, zero
    # Limit register pressure and compile time when traversing higher degrees.
    unroll: tl.constexpr = lmax <= 7
    tangents = ()  # type: tuple[tl.tensor, ...]
    for order in (tl.static_range if unroll else tl.range)(0, lmax + 1):
        if order > 0:
            diagonal = _diagonal(diagonal, x, z, order, differentiate, DOUBLE, direction)
        real, imag, real_x, real_z, imag_x, imag_z = diagonal[:6]
        if differentiate:
            current = (real, imag, real_x, zero, real_z, imag_x, zero, imag_z)  # type: tuple[tl.tensor, ...]
            previous = (zero, zero, zero, zero, zero, zero, zero, zero)  # type: tuple[tl.tensor, ...]
            if direction is not None:
                current += (diagonal[6], zero, diagonal[7], diagonal[8], zero, diagonal[9])
                previous += (zero, zero, zero, zero, zero, zero)
        else:
            current = (real, imag)
            previous = (zero, zero)
        for degree in (tl.static_range if unroll else tl.range)(order, lmax + 1):
            if degree >= first_degree:
                center = tl.cast(degree, tl.int64) * (degree + 1)
                scale = _degree_scale(degree, normalization, DOUBLE)
                positive = base + (center + order) * coefficient_stride
                negative = base + (center - order) * coefficient_stride
                if differentiate:
                    real_seed = scale * _load_signed(ptr + positive, valid, negate_seed).to(work)
                    imag_seed = scale * _load_signed(ptr + negative, valid & (order > 0), negate_seed).to(work)
                    grad_x += real_seed * current[2] + imag_seed * current[5]
                    grad_y += real_seed * current[3] + imag_seed * current[6]
                    grad_z += real_seed * current[4] + imag_seed * current[7]
                    if direction is not None:
                        hx += real_seed * current[8] + imag_seed * current[11]
                        hy += real_seed * current[9] + imag_seed * current[12]
                        hz += real_seed * current[10] + imag_seed * current[13]
                        if grad_seed is not None:
                            dr = scale * _dot3(current[2:5], direction)
                            di = scale * _dot3(current[5:8], direction)
                            if unroll:
                                tangents += (dr, di)
                            else:
                                point = grad_seed + output_base + center
                                tl.store(point + order, dr, valid)
                                tl.store(point - order, di, valid & (order > 0))
                else:
                    tl.store(ptr + positive, scale * current[0], valid)
                    tl.store(ptr + negative, scale * current[1], valid & (order > 0))
            if degree < lmax:
                previous, current = current, _advance(
                    current, previous, x, y, z, radius_squared, degree + 1, order, differentiate, DOUBLE, direction
                )
    result = (grad_x, grad_y, grad_z)  # type: tuple[tl.tensor, ...]
    if direction is not None:
        result += (hx, hy, hz) + tangents
    return result
