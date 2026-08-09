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

r"""Prepared tensor-product contractions composed from PyTorch operations.

The public operators own device, dtype and autocast preparation. This backend
contracts the prepared operands without selecting a Triton execution route.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import prod

import torch
from torch import Tensor
from torch._prims_common import make_contiguous_strides_for
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import HALF_DTYPES, empty_with_dependencies, is_compiling, resolve_neg_for_layout

from .autocast import _cpu_autocast_dtype


def _tensor_product_extents(features: Tensor, basis: Tensor, output_shape: Sequence[int]) -> tuple[int, ...]:
    return (*features.shape[-2:], basis.shape[-2], *output_shape)


def _has_empty_tensor_product(features: Tensor, basis: Tensor, output_shape: Sequence[int]) -> bool:
    return any(statically_known_true(size == 0) for size in _tensor_product_extents(features, basis, output_shape))


def _tensor_product_adjoint_live(features: Tensor, basis: Tensor, output_shape: Sequence[int]) -> int:
    return prod(torch.sym_min(size, 1) for size in _tensor_product_extents(features, basis, output_shape))


def _tensor_product_adjoint_fake(value: Tensor, live: int) -> Tensor:
    strides = tuple(live * stride for stride in make_contiguous_strides_for(value.shape))
    return torch.empty_strided(value.shape, strides, dtype=value.dtype, device=value.device)


def _zero_tensor_product_adjoint(value: Tensor) -> Tensor:
    return torch.zeros((), device=value.device, dtype=value.dtype).expand(value.shape)


def _tensor_product_adjoint_reads(needs: tuple[bool, bool, bool]) -> tuple[bool, bool, bool]:
    features, basis, weights = needs
    return basis or weights, features or weights, features or basis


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
    # Keep the two contractions connected in FP32, including during higher-order AD.
    dtype = grad.dtype
    grad = grad.float()
    features, basis, weights = (
        value.float() if read else value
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


def _weighted_tensor_product_composed(features: Tensor, basis: Tensor, radial_weights: Tensor) -> Tensor:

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
    projected = projected.reshape(*projected.shape[:-1], num_basis, dim_out).flatten(-3, -2)
    return torch.matmul(radial_weights, projected)
