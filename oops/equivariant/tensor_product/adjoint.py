# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from collections.abc import Sequence
from math import prod

import torch
from torch import Tensor
from torch._prims_common import make_contiguous_strides_for
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import empty_with_dependencies


def _tensor_product_extents(features: Tensor, basis: Tensor, output_shape: Sequence[int]) -> tuple[int, ...]:
    return (*features.shape[-2:], basis.shape[-2], *output_shape)


def _has_empty_tensor_product(features: Tensor, basis: Tensor, output_shape: Sequence[int]) -> bool:
    return any(statically_known_true(size == 0) for size in _tensor_product_extents(features, basis, output_shape))


def _tensor_product_adjoint_live(features: Tensor, basis: Tensor, output_shape: Sequence[int]) -> int:
    return prod(torch.sym_min(size, 1) for size in _tensor_product_extents(features, basis, output_shape))


def _tensor_product_adjoint_fake(value: Tensor, live: int, shape: tuple[int, ...] | None = None) -> Tensor:
    shape = value.shape if shape is None else shape
    strides = tuple(live * stride for stride in make_contiguous_strides_for(shape))
    return torch.empty_strided(shape, strides, dtype=value.dtype, device=value.device)


def _zero_tensor_product_adjoint(value: Tensor) -> Tensor:
    return torch.zeros((), device=value.device, dtype=value.dtype).expand(value.shape)


def _tensor_product_adjoint_reads(needs: tuple[bool, bool, bool]) -> tuple[bool, bool, bool]:
    features, basis, weights = needs
    return basis or weights, features or weights, features or basis


def _tensor_product_mixed_adjoint(operands, directions, needs, forward, adjoint, *, fuse=True):
    gradients: list[Tensor | None] = [None] * 4
    if fuse and not torch.is_grad_enabled():
        present = tuple(value is not None for value in directions)
        if needs[0] and any(present):
            gradients[0] = forward(*operands, directions)
        # Accumulate both cross terms before storing a gradient. In particular
        # dW has the size of an entire batch of radial matrices.
        wanted = tuple(
            active and any(i != j and defined for j, defined in enumerate(present))
            for i, active in enumerate(needs[1:4])
        )
        if any(wanted):
            gradients[1:] = adjoint(*operands, wanted, directions)
        return gradients
    # The expression is linear in each operand. Replacing one by its
    # direction gives the upstream derivative and the two cross terms.
    for factor, direction in enumerate(directions):
        if direction is None:
            continue
        values = list(operands)
        values[factor] = direction
        if needs[0]:
            value = forward(*values, None)
            gradients[0] = value if gradients[0] is None else gradients[0] + value
        wanted = tuple(i != factor and enabled for i, enabled in enumerate(needs[1:4]))
        if any(wanted):
            for index, partial in enumerate(adjoint(*values, wanted, None), 1):
                if partial is not None:
                    gradients[index] = partial if gradients[index] is None else gradients[index] + partial
    return gradients


def _empty_tensor_product_adjoint(
    operands: Sequence[Tensor],
    needs: Sequence[bool],
    *,
    cotangent: Tensor | None = None,
) -> tuple[Tensor | None, ...]:
    if cotangent is None:
        return tuple(
            _zero_tensor_product_adjoint(value) if needed else None
            for value, needed in zip(operands, needs, strict=True)
        )
    reference = operands[0]
    zero = torch.zeros((), device=reference.device, dtype=reference.dtype)
    zero = empty_with_dependencies(zero, cotangent, *operands).pow(3)
    return tuple(
        zero.to(value.dtype).expand(value.shape) if needed else None
        for value, needed in zip(operands, needs, strict=True)
    )


@torch.autocast("cuda", enabled=False)
def _dense_tensor_product_adjoint(
    grad: Tensor, features: Tensor, basis: Tensor, weights: Tensor, needs: tuple[bool, bool, bool]
) -> tuple[Tensor | None, ...]:
    if _has_empty_tensor_product(features, basis, grad.shape):
        return _empty_tensor_product_adjoint((features, basis, weights), needs, cotangent=grad)
    # Keep the two contractions connected in at least FP32, including during higher-order AD.
    dtype = grad.dtype
    work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    grad = grad.to(work_dtype)
    features, basis, weights = (
        value.to(work_dtype) if read else value
        for value, read in zip((features, basis, weights), _tensor_product_adjoint_reads(needs), strict=True)
    )
    cin, din = features.shape[-2:]
    bases, dout = basis.shape[-2:]
    basis_view = basis.reshape(*basis.shape[:-3], din, bases * dout)
    df = db = dw = None
    if needs[0] or needs[1]:
        projected_grad = torch.matmul(weights.transpose(-1, -2), grad)
        projected_grad = projected_grad.reshape(*projected_grad.shape[:-2], cin, bases * dout)
        if needs[0]:
            df = torch.matmul(projected_grad, basis_view.transpose(-1, -2))
        if needs[1]:
            db = torch.matmul(features.transpose(-1, -2), projected_grad).reshape_as(basis)
    if needs[2]:
        projected = torch.matmul(features, basis_view)
        projected = projected.reshape(*projected.shape[:-2], cin * bases, dout)
        dw = torch.matmul(grad, projected.transpose(-1, -2))
    return tuple(value.to(dtype) if value is not None else None for value in (df, db, dw))


def _empty_tensor_product_output(
    operands: tuple[Tensor, Tensor, Tensor], output_shape: tuple[int, ...], *, dtype: torch.dtype
) -> Tensor:
    reference = operands[0]
    zero = torch.zeros((), device=reference.device, dtype=reference.dtype)
    zero = empty_with_dependencies(zero, *operands)
    # Keep the trilinear dependency degree without reading empty contraction storage.
    return zero.pow(3).to(dtype).expand(output_shape).clone()
