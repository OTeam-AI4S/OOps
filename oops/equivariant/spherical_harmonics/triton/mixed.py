# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from oops.core.triton import row_offset
from oops.runtime import cuda_device_context, forward_mode_active, native_autograd, plain_tensor_call
from oops.runtime.cuda import launch_program_tiles

from ..native import spherical_harmonics_vjp
from .generic import (
    _SPHERICAL_HARMONICS_NORMALIZATIONS,
    _prepare_rows,
    _prepared_spherical_harmonics_plan,
    _spherical_harmonics_backward_impl,
)
from .kernel import _direction_adjoint, _load_coordinates, _store_harmonic_tile
from .normalization import _clamped_direction
from .regular import _dot3, _regular_harmonics_tail


@triton.constexpr_function
def _tangent_index(lmax, degree, order):
    # Orders are traversed outside degrees. The real and imaginary parts
    # of each order are adjacent, and the constant band is omitted.
    m = abs(order)
    return 2 * (degree - 1 + m * lmax - m * (m - 1) // 2) + int(order < 0)


@triton.jit
def _mixed_harmonics(
    vectors,
    seed,
    direction,
    grad_vectors,
    grad_seed,
    rows,
    vector_strides,
    direction_strides,
    seed_stride,
    coefficient_stride,
    vector_shape: tl.constexpr,
    vector_steps: tl.constexpr,
    direction_shape: tl.constexpr,
    direction_steps: tl.constexpr,
    seed_shape: tl.constexpr,
    seed_steps: tl.constexpr,
    negate_vector: tl.constexpr,
    negate_direction: tl.constexpr,
    negate_seed: tl.constexpr,
    lmax: tl.constexpr,
    normalize: tl.constexpr,
    normalization: tl.constexpr,
    eps: tl.constexpr,
    block_vectors: tl.constexpr,
    DOUBLE: tl.constexpr,
    program_start=None,
):
    block = tl.program_id(0).to(tl.int64)
    if program_start is not None:
        block += tl.cast(program_start, tl.int64)
    row = block * block_vectors + tl.arange(0, block_vectors)
    active = row < rows
    x, y, z = _load_coordinates(vectors, row, active, vector_strides, negate_vector, vector_shape, vector_steps, DOUBLE)
    vector = _load_coordinates(
        direction, row, active, direction_strides, negate_direction, direction_shape, direction_steps, DOUBLE
    )
    if normalize:
        x, y, z, inv, above = _clamped_direction(x, y, z, eps, DOUBLE)
        tangent = _direction_adjoint(x, y, z, vector, above, inv)
    else:
        tangent = vector

    base = row_offset(row, seed_shape, seed_steps) if len(seed_shape) else row * seed_stride
    result = row * ((lmax + 1) ** 2)
    derivatives = _regular_harmonics_tail(
        seed,
        base,
        tl.cast(coefficient_stride, tl.int64),
        active,
        x,
        y,
        z,
        lmax,
        normalization,
        True,
        negate_seed,
        DOUBLE,
        1,
        tangent,
        grad_seed,
        result,
    )
    gradient, change = derivatives[:3], derivatives[3:6]
    if grad_seed is not None:
        if len(derivatives) > 6:
            values = (tl.zeros(x.shape, x.dtype),)  # type: tuple[tl.tensor, ...]
            for degree in tl.static_range(1, lmax + 1):
                for order in tl.static_range(-degree, degree + 1):
                    values += (derivatives[6 + _tangent_index(lmax, degree, order)],)
            _store_harmonic_tile(grad_seed, result, active, values, block_vectors)
        else:
            tl.store(grad_seed + result, 0.0, active)
    if normalize:
        # J is the symmetric Jacobian of clamped normalization. The product
        # rule gives J @ change + dJ[vector] @ gradient above the clamp.
        unit = x, y, z
        projected = _direction_adjoint(x, y, z, gradient, above, inv)
        change = _direction_adjoint(x, y, z, change, above, inv)
        normal = _dot3(unit, gradient)
        lateral = _dot3(tangent, gradient)
        radial = _dot3(unit, vector)
    for axis in tl.static_range(3):
        value = change[axis]
        if normalize:
            correction = tangent[axis] * normal + unit[axis] * lateral + projected[axis] * radial
            value -= tl.where(above, inv * correction, 0.0)
        tl.store(grad_vectors + 3 * row + axis, value, active)


def _mixed_backward(
    vectors: Tensor,
    seed: Tensor,
    direction: Tensor,
    lmax: int,
    normalize: bool,
    normalization: str,
    eps: float,
    need_seed: bool,
) -> tuple[Tensor, Tensor | None]:
    rows = vectors.numel() // 3
    plan = _prepared_spherical_harmonics_plan(rows, lmax, vectors.dtype)
    with cuda_device_context(vectors.device):
        grad_vectors = torch.empty_like(vectors, memory_format=torch.contiguous_format)
        grad_seed = torch.empty_like(seed, memory_format=torch.contiguous_format) if need_seed else None
        vectors, strides, shape, steps = _prepare_rows(vectors, rows)
        direction, d_strides, d_shape, d_steps = _prepare_rows(direction, rows)
        seed, s_strides, s_shape, s_steps = _prepare_rows(seed, rows)
        launch_program_tiles(
            _mixed_harmonics,
            plan.programs,
            vectors,
            seed,
            direction,
            grad_vectors,
            grad_seed,
            rows,
            strides,
            d_strides,
            *(s_strides if s_strides is not None else (plan.coeffs, 1)),
            shape,
            steps,
            d_shape,
            d_steps,
            s_shape,
            s_steps,
            vectors.is_neg(),
            direction.is_neg(),
            seed.is_neg(),
            lmax,
            normalize,
            _SPHERICAL_HARMONICS_NORMALIZATIONS[normalization],
            eps,
            plan.block_vectors,
            vectors.dtype == torch.float64,
            num_warps=plan.num_warps,
        )
    return grad_vectors, grad_seed


class _DifferentiableVJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vectors, seed, lmax, normalize, normalization, eps):
        ctx.save_for_backward(vectors, seed)
        ctx.options = lmax, normalize, normalization, eps
        return _spherical_harmonics_backward_impl(seed, vectors, *ctx.options)

    @staticmethod
    def backward(ctx, direction):
        vectors, seed = ctx.saved_tensors
        need_seed = ctx.needs_input_grad[1]
        create_graph = torch.is_grad_enabled()
        if (
            create_graph
            or not plain_tensor_call(vectors, seed, direction)
            or forward_mode_active(direction)
            or torch._C._functorch.is_legacy_batchedtensor(direction)
        ):
            with native_autograd():
                points = vectors.view_as(vectors)
                cotangent = seed.view_as(seed) if need_seed else seed
                result = spherical_harmonics_vjp(points, cotangent, *ctx.options)
                targets = (points, cotangent) if need_seed else (points,)
                values = torch.autograd.grad(result, targets, direction, create_graph=create_graph, allow_unused=True)
            return values[0], values[1] if need_seed else None, None, None, None, None
        dx, ds = _mixed_backward(vectors, seed, direction, *ctx.options, need_seed)
        return dx, ds, None, None, None, None


def differentiable_harmonics_vjp(
    vectors: Tensor,
    seed: Tensor,
    lmax: int,
    normalize: bool = True,
    normalization: str = "integral",
    eps: float = 1e-12,
) -> Tensor:
    if (
        plain_tensor_call(vectors, seed)
        and not forward_mode_active(seed)
        and not torch._C._functorch.is_legacy_batchedtensor(seed)
        and vectors.numel()
    ):
        return _DifferentiableVJP.apply(vectors, seed, lmax, normalize, normalization, eps)
    return spherical_harmonics_vjp(vectors, seed, lmax, normalize, normalization, eps)
