# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import math

import triton
import triton.language as tl

from oops.core.triton import row_offset

from .normalization import _clamped_direction
from .regular import _load_signed, _regular_harmonics_tail, _regular_harmonics_tile


@triton.constexpr_function
def _normalization_scale(degree, normalization):
    if normalization == 0:
        return 1.0
    return math.sqrt(4 * math.pi / (2 * degree + 1 if normalization == 2 else 1))


@triton.jit
def _degree_two(x, y, z, scale: tl.constexpr, DOUBLE: tl.constexpr = False):
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    cross = tl.full((), 1.0925484305920792 * scale, work)
    middle = tl.full((), 0.31539156525252005 * scale, work)
    difference = tl.full((), 0.5462742152960396 * scale, work)
    two = tl.full((), 2.0, work)
    xx, yy, zz = x * x, y * y, z * z
    return cross * x * z, cross * x * y, middle * (two * yy - xx - zz), cross * y * z, difference * (zz - xx)


@triton.jit
def _load_coordinates(
    vectors_ptr,
    row,
    active,
    strides,
    negate: tl.constexpr,
    row_shape: tl.constexpr = (),
    row_strides: tl.constexpr = (),
    DOUBLE: tl.constexpr = False,
):
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    if strides is None:
        row_stride, coordinate_stride = 3, 1
    else:
        row_stride, coordinate_stride = strides
        coordinate_stride = coordinate_stride.to(tl.int64)
    base = row_offset(row, row_shape, row_strides) if len(row_shape) else row * row_stride
    x = _load_signed(vectors_ptr + base, active, negate).to(work)
    y = _load_signed(vectors_ptr + base + coordinate_stride, active, negate).to(work)
    z = _load_signed(vectors_ptr + base + 2 * coordinate_stride, active, negate).to(work)
    return x, y, z


@triton.constexpr_function
def _levels(width):
    return width.bit_length() - 1


@triton.jit
def _store_harmonic_tile(out, base, valid, values, rows: tl.constexpr):
    # Interleave columns into a dense row tile before writing to global memory.
    width: tl.constexpr = triton.next_power_of_2(len(values))
    columns: tl.constexpr = len(values)
    for _ in tl.static_range(columns, width):
        values += (values[0],)
    for stage in tl.static_range(_levels(width)):
        pairs = ()  # type: tuple[tl.tensor, ...]
        for index in tl.static_range(width >> (stage + 1)):
            pairs += (tl.join(values[index], values[index + (width >> (stage + 1))]),)
        values = pairs
    col = tl.arange(0, width)
    packed = tl.reshape(values[0], (rows, width))
    tl.store(out + base[:, None] + col[None, :], packed, valid[:, None] & (col[None, :] < columns))


@triton.jit
def _spherical_harmonics_forward(
    vectors_ptr,
    out_ptr,
    num_vectors,
    lmax: tl.constexpr,
    normalize: tl.constexpr,
    normalization: tl.constexpr,
    eps: tl.constexpr,
    block_vectors: tl.constexpr,
    strides=None,
    negate: tl.constexpr = False,
    row_shape: tl.constexpr = (),
    row_strides: tl.constexpr = (),
    DOUBLE: tl.constexpr = False,
    program_start=None,
) -> None:
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    block = tl.program_id(0).to(tl.int64)
    if program_start is not None:
        block += tl.cast(program_start, tl.int64)
    offsets = block * block_vectors + tl.arange(0, block_vectors)
    mask = offsets < num_vectors
    element_base = offsets

    x, y, z = _load_coordinates(vectors_ptr, element_base, mask, strides, negate, row_shape, row_strides, DOUBLE)
    if normalize:
        x, y, z, _, _ = _clamped_direction(x, y, z, eps, DOUBLE)

    coeffs = (lmax + 1) * (lmax + 1)
    scale1: tl.constexpr = _normalization_scale(1, normalization)
    scale2: tl.constexpr = _normalization_scale(2, normalization)

    degree0_value = tl.full((block_vectors,), 1.0 if normalization != 0 else 0.28209479177387814, work)
    values = (degree0_value,)  # type: tuple[tl.tensor, ...]
    if lmax >= 1:
        degree1_scale = tl.full((), 1.0 if normalization == 2 else 0.4886025119029199 * scale1, work)
        values += (degree1_scale * x, degree1_scale * y, degree1_scale * z)
    if lmax >= 2:
        values += _degree_two(x, y, z, scale2, DOUBLE)

    # Bound the unrolled prefix to one 64-column tile for arbitrary degrees.
    last: tl.constexpr = min(lmax, 7)
    if last > 2:
        values += _regular_harmonics_tile(x, y, z, last, normalization, DOUBLE)
    _store_harmonic_tile(out_ptr, element_base * coeffs, mask, values, block_vectors)
    if lmax > last:
        _regular_harmonics_tail(
            out_ptr,
            element_base * coeffs,
            1,
            mask,
            x,
            y,
            z,
            lmax,
            normalization,
            False,
            False,
            DOUBLE,
            last + 1,
        )


@triton.jit
def _harmonic_vjp(
    x,
    y,
    z,
    grad_degree1,
    grad_degree2,
    lmax: tl.constexpr,
    normalization: tl.constexpr,
    DOUBLE: tl.constexpr = False,
):
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    # Degree zero is constant, so its vector derivative is zero.
    scale1: tl.constexpr = _normalization_scale(1, normalization)
    scale2: tl.constexpr = _normalization_scale(2, normalization)

    grad_x = tl.zeros(x.shape, dtype=work)
    grad_y = tl.zeros(x.shape, dtype=work)
    grad_z = tl.zeros(x.shape, dtype=work)

    if lmax >= 1:
        degree1_scale = tl.full((), 1.0 if normalization == 2 else 0.4886025119029199 * scale1, work)
        grad_1x, grad_1y, grad_1z = grad_degree1
        grad_x += degree1_scale * grad_1x.to(work)
        grad_y += degree1_scale * grad_1y.to(work)
        grad_z += degree1_scale * grad_1z.to(work)

    if lmax >= 2:
        cross_scale = tl.full((), 1.0925484305920792 * scale2, work)
        middle_scale = tl.full((), 0.31539156525252005 * scale2, work)
        difference_scale = tl.full((), 0.5462742152960396 * scale2, work)
        two = tl.full((), 2.0, work)
        four = tl.full((), 4.0, work)
        grad_xz, grad_xy, grad_mid, grad_yz, grad_difference = grad_degree2
        grad_xz = grad_xz.to(work)
        grad_xy = grad_xy.to(work)
        grad_mid = grad_mid.to(work)
        grad_yz = grad_yz.to(work)
        grad_difference = grad_difference.to(work)
        middle = middle_scale * grad_mid
        difference = difference_scale * grad_difference
        grad_x += cross_scale * (z * grad_xz + y * grad_xy) - two * x * (middle + difference)
        grad_y += cross_scale * (x * grad_xy + z * grad_yz) + four * y * middle
        grad_z += cross_scale * (x * grad_xz + y * grad_yz) - two * z * (middle - difference)

    return grad_x, grad_y, grad_z


@triton.jit
def _direction_adjoint(x, y, z, gradient, above_clamp, inverse_length):
    grad_x, grad_y, grad_z = gradient
    projection = x * grad_x + y * grad_y + z * grad_z
    tangent_x = tl.where(above_clamp, grad_x - x * projection, grad_x)
    tangent_y = tl.where(above_clamp, grad_y - y * projection, grad_y)
    tangent_z = tl.where(above_clamp, grad_z - z * projection, grad_z)
    return (
        (tangent_x * inverse_length).to(x.dtype),
        (tangent_y * inverse_length).to(x.dtype),
        (tangent_z * inverse_length).to(x.dtype),
    )


@triton.jit
def _spherical_harmonics_vector_vjp(
    x,
    y,
    z,
    grad_degree1,
    grad_degree2,
    lmax: tl.constexpr,
    normalize: tl.constexpr,
    normalization: tl.constexpr,
    eps: tl.constexpr,
    DOUBLE: tl.constexpr = False,
):
    if not normalize or lmax == 0:
        return _harmonic_vjp(x, y, z, grad_degree1, grad_degree2, lmax, normalization, DOUBLE)

    u, v, w, inverse_length, above_clamp = _clamped_direction(x, y, z, eps, DOUBLE)
    gradient = _harmonic_vjp(u, v, w, grad_degree1, grad_degree2, lmax, normalization, DOUBLE)
    return _direction_adjoint(u, v, w, gradient, above_clamp, inverse_length)


@triton.jit
def _spherical_harmonics_backward(
    vectors_ptr,
    upstream,
    grad_vectors_ptr,
    num_vectors,
    grad_vector_stride,
    grad_coeff_stride,
    lmax: tl.constexpr,
    normalize: tl.constexpr,
    normalization: tl.constexpr,
    eps: tl.constexpr,
    block_vectors: tl.constexpr,
    strides=None,
    negate: tl.constexpr = False,
    row_shape: tl.constexpr = (),
    row_strides: tl.constexpr = (),
    grad_negate: tl.constexpr = False,
    grad_row_shape: tl.constexpr = (),
    grad_row_strides: tl.constexpr = (),
    DOUBLE: tl.constexpr = False,
    program_start=None,
) -> None:
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    block = tl.program_id(0).to(tl.int64)
    if program_start is not None:
        block += tl.cast(program_start, tl.int64)
    offsets = block * block_vectors + tl.arange(0, block_vectors)
    mask = offsets < num_vectors
    element_base = offsets

    x, y, z = _load_coordinates(vectors_ptr, element_base, mask, strides, negate, row_shape, row_strides, DOUBLE)
    grad_coeff_stride = tl.cast(grad_coeff_stride, tl.int64)
    grad_base = (
        row_offset(element_base, grad_row_shape, grad_row_strides)
        if len(grad_row_shape)
        else element_base * grad_vector_stride
    )
    zero = tl.zeros((block_vectors,), dtype=work)
    grad_degree1 = (zero, zero, zero)
    grad_degree2 = (zero, zero, zero, zero, zero)
    if lmax >= 1:
        base = grad_base + 1 * grad_coeff_stride
        grad_degree1 = (
            _load_signed(upstream + base, mask, grad_negate).to(work),
            _load_signed(upstream + base + grad_coeff_stride, mask, grad_negate).to(work),
            _load_signed(upstream + base + 2 * grad_coeff_stride, mask, grad_negate).to(work),
        )
    if lmax >= 2:
        base = grad_base + 4 * grad_coeff_stride
        grad_degree2 = (
            _load_signed(upstream + base, mask, grad_negate).to(work),
            _load_signed(upstream + base + grad_coeff_stride, mask, grad_negate).to(work),
            _load_signed(upstream + base + 2 * grad_coeff_stride, mask, grad_negate).to(work),
            _load_signed(upstream + base + 3 * grad_coeff_stride, mask, grad_negate).to(work),
            _load_signed(upstream + base + 4 * grad_coeff_stride, mask, grad_negate).to(work),
        )
    if lmax > 2:
        u, v, w = x, y, z
        if normalize:
            u, v, w, inverse_length, above_clamp = _clamped_direction(x, y, z, eps, DOUBLE)
        tail_x, tail_y, tail_z = _regular_harmonics_tail(
            upstream,
            grad_base,
            grad_coeff_stride,
            mask,
            u,
            v,
            w,
            lmax,
            normalization,
            True,
            grad_negate,
            DOUBLE,
        )
        low_x, low_y, low_z = _harmonic_vjp(u, v, w, grad_degree1, grad_degree2, lmax, normalization, DOUBLE)
        grad_x, grad_y, grad_z = low_x + tail_x, low_y + tail_y, low_z + tail_z
        if normalize:
            grad_x, grad_y, grad_z = _direction_adjoint(u, v, w, (grad_x, grad_y, grad_z), above_clamp, inverse_length)
    else:
        grad_x, grad_y, grad_z = _spherical_harmonics_vector_vjp(
            x, y, z, grad_degree1, grad_degree2, lmax, normalize, normalization, eps, DOUBLE
        )
    tl.store(grad_vectors_ptr + element_base * 3, grad_x, mask=mask)
    tl.store(grad_vectors_ptr + element_base * 3 + 1, grad_y, mask=mask)
    tl.store(grad_vectors_ptr + element_base * 3 + 2, grad_z, mask=mask)
