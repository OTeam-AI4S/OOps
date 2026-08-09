# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    HALF_DTYPES,
    STANDARD_FLOAT_DTYPES,
    empty_with_dependencies,
    expand_to_shape,
    is_compiling,
    resolve_neg_for_layout,
)

from .adjoint import _empty_tensor_product_output
from .autocast import _cpu_autocast_dtype
from .instructions import TensorProductInstruction
from .layout import _coupling_weight_trailing_ndim
from .native_plan import _cast_projection_operand, _execute_paths, _plan_execution


def _weighted_tensor_product_native(features: Tensor, basis: Tensor, radial_weights: Tensor) -> Tensor:
    dim_out = basis.shape[-1]
    if any(statically_known_true(value.numel() == 0) for value in (features, basis, radial_weights)):
        leading = torch.broadcast_shapes(features.shape[:-2], basis.shape[:-3], radial_weights.shape[:-2])
        autocast = _cpu_autocast_dtype(features)
        dtype = features.dtype if autocast is None or features.dtype == torch.float64 else autocast
        output_shape = (*leading, radial_weights.shape[-2], dim_out)
        return _empty_tensor_product_output((features, basis, radial_weights), output_shape, dtype=dtype)

    if is_compiling() and features.device.type in ("cpu", "cuda"):
        features, basis, radial_weights = (resolve_neg_for_layout(value) for value in (features, basis, radial_weights))
    if features.is_cuda:
        with torch.autocast("cuda", enabled=False):
            if features.dtype in HALF_DTYPES:
                return _contract(features.float(), basis.float(), radial_weights.float()).to(features.dtype)
            return _contract(features, basis, radial_weights)
    return _contract(features, basis, radial_weights)


def _contract(features: Tensor, basis: Tensor, radial_weights: Tensor) -> Tensor:
    dim_in, num_basis, dim_out = basis.shape[-3:]
    basis_view = basis.reshape(*basis.shape[:-3], dim_in, num_basis * dim_out)
    projected = torch.matmul(features, basis_view)
    projected = projected.reshape(*projected.shape[:-2], features.shape[-2] * num_basis, dim_out)
    return torch.matmul(radial_weights, projected)


def _equivariant_tensor_product_native(
    features: Tensor,
    basis: Tensor,
    weights: Tensor,
    instructions: Sequence[TensorProductInstruction],
    *,
    output_channels: int,
    output_dim: int,
    prepared_dtype: torch.dtype | None = None,
) -> Tensor:
    leading_shape = torch.broadcast_shapes(features.shape[:-2], basis.shape[:-3], weights.shape[:-2])
    output_shape = (*leading_shape, output_channels, output_dim)
    blocks, runs, chunk_rows, operand_slices, projection_live = _plan_execution(
        features,
        basis,
        weights,
        instructions,
        output_channels,
        prepared_dtype=prepared_dtype,
    )
    operands = features, basis, weights
    if (
        (
            not projection_live
            or not any(active for _, _, active in runs)
            or any(statically_known_true(size == 0) for size in (*features.shape[:-2], *basis.shape[:-3]))
        )
        and all(value.layout is torch.strided for value in operands)
        and features.dtype in (*STANDARD_FLOAT_DTYPES, torch.float64)
    ):
        dtype = features.dtype if prepared_dtype is None else prepared_dtype
        return _empty_tensor_product_output(operands, output_shape, dtype=dtype)
    if prepared_dtype is not None:
        features, basis, weights = (
            (
                _cast_projection_operand(value if slices is None else value[(..., *slices)], prepared_dtype)
                if value.dtype != prepared_dtype
                else value
            )
            for value, slices in zip(operands, operand_slices, strict=True)
        )
    if is_compiling() and features.device.type in ("cpu", "cuda"):
        features, basis, weights = (resolve_neg_for_layout(value) for value in (features, basis, weights))
    if features.is_cuda:
        with torch.autocast("cuda", enabled=False):
            if features.dtype in HALF_DTYPES:
                original_dtype = features.dtype
                return _execute_paths(
                    output_shape, features.float(), basis.float(), weights.float(), blocks, runs, chunk_rows
                ).to(original_dtype)
            return _execute_paths(output_shape, features, basis, weights, blocks, runs, chunk_rows)
    return _execute_paths(output_shape, features, basis, weights, blocks, runs, chunk_rows)


def _coupling_tensor_product_native(
    left: Tensor,
    right: Tensor,
    coefficients: Tensor,
    *,
    connection_mode: str,
    weights: Tensor | None,
    scale: float,
    symbolic: bool = False,
    leading: tuple[int, ...] | None = None,
) -> Tensor:
    r"""Pure-PyTorch ATen Clebsch–Gordan coupling across all connection modes."""
    if symbolic and leading is not None:
        left = expand_to_shape(left, (*leading, *left.shape[-2:]), "input dimensions cannot broadcast")
        right = expand_to_shape(right, (*leading, *right.shape[-2:]), "input dimensions cannot broadcast")
        if weights is not None:
            weight_tail = _coupling_weight_trailing_ndim(connection_mode)
            weights = expand_to_shape(
                weights, (*leading, *weights.shape[-weight_tail:]), "input dimensions cannot broadcast"
            )
    if is_compiling() and left.device.type in ("cpu", "cuda"):
        left = resolve_neg_for_layout(left)
        right = resolve_neg_for_layout(right)
        coefficients = resolve_neg_for_layout(coefficients)
        if weights is not None:
            weights = resolve_neg_for_layout(weights)

    upcast_half = left.dtype in HALF_DTYPES
    original_dtype = left.dtype
    if upcast_half:
        left = left.float()
        right = right.float()
        coefficients = coefficients.float()
        if weights is not None:
            weights = weights.float()

    with torch.autocast("cuda", enabled=False) if left.is_cuda else nullcontext():
        output = _contract_coupling_native(
            left,
            right,
            coefficients,
            connection_mode=connection_mode,
            weights=weights,
            scale=scale,
        )
    return output.to(original_dtype) if upcast_half else output


def _contract_coupling_native(
    left: Tensor,
    right: Tensor,
    coefficients: Tensor,
    *,
    connection_mode: str,
    weights: Tensor | None,
    scale: float,
) -> Tensor:
    if scale != 1.0:
        coefficients = coefficients * scale
    left_channels, left_dim = left.shape[-2:]
    right_channels, right_dim = right.shape[-2:]
    output_dim = coefficients.shape[-1]

    if connection_mode in ("uvw", "uvuv"):
        transposed_coefficients = coefficients.transpose(0, 1).reshape(right_dim, left_dim * output_dim)
        right_basis = torch.matmul(right, transposed_coefficients).reshape(*right.shape[:-1], left_dim, output_dim)
        flattened_basis = right_basis.movedim(-2, -3).reshape(
            *right_basis.shape[:-3], left_dim, right_channels * output_dim
        )
        projected = torch.matmul(left, flattened_basis)
        coupled = projected.reshape(*projected.shape[:-1], right_channels, output_dim)
        if connection_mode == "uvuv":
            if weights is not None:
                coupled = coupled * weights.unsqueeze(-1)
            return coupled.flatten(-3, -2)
        assert weights is not None
        flattened_weights = weights.reshape(*weights.shape[:-3], left_channels * right_channels, weights.shape[-1])
        return torch.matmul(flattened_weights.mT, coupled.flatten(-3, -2))

    if connection_mode == "uvu":
        if weights is None:
            right = right.sum(-2, keepdim=True)
        elif right_channels == 1:
            right = weights * right
        else:
            right = torch.matmul(weights, right)
    elif connection_mode == "uvv":
        if weights is None:
            left = left.sum(-2, keepdim=True)
        elif left_channels == 1:
            left = weights.mT * left
        else:
            left = torch.matmul(weights.mT, left)

    outer_products = left.unsqueeze(-1) * right.unsqueeze(-2)
    output = torch.matmul(outer_products.flatten(-2), coefficients.flatten(0, 1))
    if connection_mode == "uuw":
        return output.sum(-2, keepdim=True) if weights is None else torch.matmul(weights.mT, output)
    if connection_mode == "uuu" and weights is not None:
        return output * weights.unsqueeze(-1)
    return output
