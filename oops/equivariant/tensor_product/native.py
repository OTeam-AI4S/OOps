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

from collections.abc import Sequence
from math import prod
from typing import TYPE_CHECKING

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    HALF_DTYPES,
    STANDARD_FLOAT_DTYPES,
    empty_with_dependencies,
    is_compiling,
    resolve_neg_for_layout,
)

from ..clebsch_gordan import clebsch_gordan
from .adjoint import _empty_tensor_product_output
from .autocast import _cpu_autocast_dtype
from .instructions import TensorProductInstruction
from .native_plan import _cast_projection_operand, _execute_paths, _plan_execution

if TYPE_CHECKING:
    from .plan import TensorProductPlan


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
    if features.is_cuda and features.dtype in HALF_DTYPES:
        with torch.autocast("cuda", enabled=False):
            return _contract(features.float(), basis.float(), radial_weights.float()).to(features.dtype)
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
        and features.is_cuda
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
    return _execute_paths(output_shape, features, basis, weights, blocks, runs, chunk_rows)


def _coupling_output_channels(
    connection_mode: str,
    left_channels: int,
    right_channels: int,
    weight_channels: int | None,
) -> int:
    if connection_mode in ("uvw", "uuw"):
        return 1 if weight_channels is None else weight_channels
    if connection_mode in ("uvu", "uuu"):
        return left_channels
    if connection_mode == "uvuv":
        return left_channels * right_channels
    return right_channels


def _coupling_weight_trailing_ndim(connection_mode: str) -> int:
    if connection_mode == "uvw":
        return 3
    if connection_mode == "uuu":
        return 1
    return 2


def _pack_coupling_operand(operand: Tensor, trailing_ndim: int, leading: tuple[int, ...], batches: int) -> Tensor:
    if is_compiling():
        operand = resolve_neg_for_layout(operand)
    prefix = operand.shape[:-trailing_ndim]
    if len(leading) == 1 and len(prefix) == 1 and prefix[0] == batches:
        return operand
    if not prefix:
        return operand.unsqueeze(0).expand(batches, *operand.shape)
    if all(type(size) is int for size in prefix) and prod(prefix) == 1:
        single = operand[(0,) * len(prefix)]
        return single.unsqueeze(0).expand(batches, *single.shape)
    return operand.expand(*leading, *operand.shape[-trailing_ndim:]).reshape(batches, *operand.shape[-trailing_ndim:])


def _restore_coupling_gradient(
    gradient: Tensor | None,
    operand: Tensor,
    trailing_ndim: int,
    leading: tuple[int, ...],
) -> Tensor | None:
    if gradient is None:
        return None
    prefix = operand.shape[:-trailing_ndim]
    if gradient.shape[0] == 1 and (not prefix or (all(type(size) is int for size in prefix) and prod(prefix) == 1)):
        return gradient.reshape(operand.shape).to(operand.dtype)
    if tuple(prefix) == tuple(leading):
        return gradient.reshape(operand.shape).to(operand.dtype)
    return (
        gradient.reshape(*leading, *operand.shape[-trailing_ndim:])
        .sum_to_size(operand.shape)
        .contiguous()
        .to(operand.dtype)
    )


def _pack_plan_operand(operand: Tensor, leading: tuple[int, ...], batches: int) -> Tensor:
    if is_compiling():
        operand = resolve_neg_for_layout(operand)
    prefix = operand.shape[:-1]
    if len(leading) == 1 and len(prefix) == 1 and prefix[0] == batches:
        return operand
    if not prefix:
        return operand.unsqueeze(0).expand(batches, operand.shape[-1])
    if all(type(size) is int for size in prefix) and prod(prefix) == 1:
        single = operand[(0,) * len(prefix)]
        return single.unsqueeze(0).expand(batches, single.shape[-1])
    return operand.expand(*leading, operand.shape[-1]).reshape(batches, operand.shape[-1])


def _restore_plan_gradient(gradient: Tensor | None, operand: Tensor, leading: tuple[int, ...]) -> Tensor | None:
    if gradient is None:
        return None
    prefix = operand.shape[:-1]
    if gradient.shape[0] == 1 and (not prefix or (all(type(size) is int for size in prefix) and prod(prefix) == 1)):
        return gradient.reshape(operand.shape).to(operand.dtype)
    if tuple(prefix) == tuple(leading):
        return gradient.reshape(operand.shape).to(operand.dtype)
    return gradient.reshape(*leading, operand.shape[-1]).sum_to_size(operand.shape).contiguous().to(operand.dtype)


def _coupling_tensor_product_native(
    left: Tensor,
    right: Tensor,
    coefficients: Tensor,
    *,
    connection_mode: str,
    weights: Tensor | None,
    scale: float,
) -> Tensor:
    r"""Pure-PyTorch ATen Clebsch–Gordan coupling across all connection modes."""
    if is_compiling() and left.device.type in ("cpu", "cuda"):
        left = resolve_neg_for_layout(left)
        right = resolve_neg_for_layout(right)
        coefficients = resolve_neg_for_layout(coefficients)
        if weights is not None:
            weights = resolve_neg_for_layout(weights)

    upcast_half = left.is_cuda and left.dtype in HALF_DTYPES
    original_dtype = left.dtype
    if upcast_half:
        left = left.float()
        right = right.float()
        coefficients = coefficients.float()
        if weights is not None:
            weights = weights.float()

    with torch.autocast("cuda", enabled=False):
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


def _coupling_coefficients_gradient_native(
    upstream: Tensor,
    left: Tensor,
    right: Tensor,
    weights: Tensor | None,
    connection_mode: str,
    scale: float,
    left_dim: int,
    right_dim: int,
    output_dim: int,
) -> Tensor:
    batches = upstream.shape[0]
    work_dtype = torch.float64 if upstream.dtype == torch.float64 else torch.float32
    grad_coefficients = torch.zeros((left_dim * right_dim, output_dim), dtype=work_dtype, device=upstream.device)
    if batches == 0:
        return grad_coefficients.reshape(left_dim, right_dim, output_dim).to(upstream.dtype)
    left_channels = left.shape[1]
    right_channels = right.shape[1]
    chunk_rows = max(
        1,
        min(
            batches,
            (8 << 20)
            // max(
                1,
                max(left_channels, right_channels) * left_dim * right_dim * grad_coefficients.element_size(),
            ),
        ),
    )
    with torch.autocast("cuda", enabled=False):
        for start in range(0, batches, chunk_rows):
            stop = min(batches, start + chunk_rows)
            left_chunk = left[start:stop].resolve_neg().to(work_dtype)
            right_chunk = right[start:stop].resolve_neg().to(work_dtype)
            upstream_chunk = upstream[start:stop].resolve_neg().to(work_dtype)
            weights_chunk = None if weights is None else weights[start:stop].resolve_neg().to(work_dtype)
            if connection_mode == "uuu":
                if weights_chunk is not None:
                    upstream_chunk = upstream_chunk * weights_chunk.unsqueeze(-1)
                outer_chunk = (left_chunk.unsqueeze(-1) * right_chunk.unsqueeze(-2)).reshape(-1, left_dim * right_dim)
                grad_coefficients.addmm_(outer_chunk.T, upstream_chunk.reshape(-1, output_dim))
            elif connection_mode == "uvu":
                projected_right = (
                    right_chunk.sum(-2, keepdim=True)
                    if weights_chunk is None
                    else torch.matmul(weights_chunk, right_chunk)
                )
                outer_chunk = (left_chunk.unsqueeze(-1) * projected_right.unsqueeze(-2)).reshape(
                    -1, left_dim * right_dim
                )
                grad_coefficients.addmm_(outer_chunk.T, upstream_chunk.reshape(-1, output_dim))
            elif connection_mode == "uvv":
                projected_left = (
                    left_chunk.sum(-2, keepdim=True)
                    if weights_chunk is None
                    else torch.matmul(weights_chunk.mT, left_chunk)
                )
                outer_chunk = (projected_left.unsqueeze(-1) * right_chunk.unsqueeze(-2)).reshape(
                    -1, left_dim * right_dim
                )
                grad_coefficients.addmm_(outer_chunk.T, upstream_chunk.reshape(-1, output_dim))
            elif connection_mode == "uuw":
                projected_upstream = (
                    upstream_chunk.expand(-1, left_channels, -1)
                    if weights_chunk is None
                    else torch.matmul(weights_chunk, upstream_chunk)
                )
                outer_chunk = (left_chunk.unsqueeze(-1) * right_chunk.unsqueeze(-2)).reshape(-1, left_dim * right_dim)
                grad_coefficients.addmm_(outer_chunk.T, projected_upstream.reshape(-1, output_dim))
            elif connection_mode == "uvuv":
                reshaped_upstream = upstream_chunk.reshape(stop - start, left_channels, right_channels, output_dim)
                if weights_chunk is not None:
                    reshaped_upstream = reshaped_upstream * weights_chunk.unsqueeze(-1)
                left_upstream = torch.matmul(
                    left_chunk.mT,
                    reshaped_upstream.reshape(stop - start, left_channels, right_channels * output_dim),
                )
                permuted_upstream = left_upstream.reshape(stop - start, left_dim, right_channels, output_dim).movedim(
                    2, 1
                )
                for left_axis in range(left_dim):
                    grad_coefficients[left_axis * right_dim : (left_axis + 1) * right_dim].addmm_(
                        right_chunk.reshape(-1, right_dim).T,
                        permuted_upstream[:, :, left_axis, :].reshape(-1, output_dim),
                    )
            elif connection_mode == "uvw":
                assert weights_chunk is not None
                flattened_weights = weights_chunk.reshape(
                    stop - start, left_channels * right_channels, weights_chunk.shape[-1]
                )
                pair_cotangent = torch.matmul(flattened_weights, upstream_chunk).reshape(
                    stop - start, left_channels, right_channels, output_dim
                )
                left_upstream = torch.matmul(
                    left_chunk.mT,
                    pair_cotangent.reshape(stop - start, left_channels, right_channels * output_dim),
                )
                permuted_upstream = left_upstream.reshape(stop - start, left_dim, right_channels, output_dim).movedim(
                    2, 1
                )
                for left_axis in range(left_dim):
                    grad_coefficients[left_axis * right_dim : (left_axis + 1) * right_dim].addmm_(
                        right_chunk.reshape(-1, right_dim).T,
                        permuted_upstream[:, :, left_axis, :].reshape(-1, output_dim),
                    )
    return (grad_coefficients * scale).reshape(left_dim, right_dim, output_dim).to(upstream.dtype)


def _tensor_product_plan_native(
    plan: TensorProductPlan,
    left: Tensor,
    right: Tensor,
    weights: Tensor | None,
    leading: tuple[int, ...],
) -> Tensor:
    r"""Pure-PyTorch ATen multi-path execution for CPU, float64, functorch, and higher-order AD."""
    output_total_dim = plan.irreps_out.dim
    operands = (left, right) if weights is None else (left, right, weights)
    if not plan.instructions or output_total_dim == 0:
        zero = torch.zeros((), device=left.device, dtype=left.dtype)
        zero = empty_with_dependencies(zero, *operands)
        return zero.pow(len(operands)).expand(*leading, output_total_dim).clone()

    left_slices = plan.irreps_in1.slices()
    right_slices = plan.irreps_in2.slices()
    left_blocks = [
        left[..., block_slice].reshape(*left.shape[:-1], mul_irrep.mul, mul_irrep.ir.dim)
        for block_slice, mul_irrep in zip(left_slices, plan.irreps_in1, strict=True)
    ]
    right_blocks = [
        right[..., block_slice].reshape(*right.shape[:-1], mul_irrep.mul, mul_irrep.ir.dim)
        for block_slice, mul_irrep in zip(right_slices, plan.irreps_in2, strict=True)
    ]
    output_contributions: list[list[Tensor]] = [[] for _ in plan.irreps_out]

    for instruction in plan.instructions:
        if instruction.path_weight == 0.0 or 0 in instruction.path_shape:
            continue
        _, left_irrep = plan.irreps_in1[instruction.i_in1]
        _, right_irrep = plan.irreps_in2[instruction.i_in2]
        output_channels, output_irrep = plan.irreps_out[instruction.i_out]
        if instruction.has_weight:
            assert weights is not None and instruction.weight_slice is not None
            path_weights = weights[..., instruction.weight_slice].reshape(*weights.shape[:-1], *instruction.path_shape)
        else:
            path_weights = None
        coefficients = clebsch_gordan(
            left_irrep.l,
            right_irrep.l,
            output_irrep.l,
            dtype=left.dtype,
            device=left.device,
        )
        coupled = _coupling_tensor_product_native(
            left_blocks[instruction.i_in1],
            right_blocks[instruction.i_in2],
            coefficients,
            connection_mode=instruction.connection_mode,
            weights=path_weights,
            scale=float(instruction.path_weight),
        )
        flattened = coupled.reshape(*coupled.shape[:-2], output_channels * output_irrep.dim)
        if tuple(flattened.shape[:-1]) != tuple(leading):
            flattened = flattened.expand(*leading, output_channels * output_irrep.dim)
        output_contributions[instruction.i_out].append(flattened)

    output_blocks: list[Tensor] = []
    dependency_zero: Tensor | None = None
    for contributions, (output_channels, output_irrep) in zip(output_contributions, plan.irreps_out, strict=True):
        width = output_channels * output_irrep.dim
        if width == 0:
            continue
        if contributions:
            accumulated = contributions[0]
            for term in contributions[1:]:
                accumulated = accumulated + term
            output_blocks.append(accumulated)
        else:
            if dependency_zero is None:
                zero = torch.zeros((), device=left.device, dtype=left.dtype)
                dependency_zero = empty_with_dependencies(zero, *operands).pow(len(operands))
            output_blocks.append(dependency_zero.expand(*leading, width))

    if not output_blocks:
        zero = torch.zeros((), device=left.device, dtype=left.dtype)
        return empty_with_dependencies(zero, *operands).pow(len(operands)).expand(*leading, 0).clone()
    if len(output_blocks) == 1:
        return output_blocks[0].clone() if not output_blocks[0].is_contiguous() else output_blocks[0]
    return torch.cat(output_blocks, dim=-1)
