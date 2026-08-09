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

from math import prod

from torch import Tensor

from oops.runtime import (
    broadcast_shapes,
    is_compiling,
    plain_tensor_call,
    require_shape,
    resolve_neg_for_layout,
)


def _check_tensor_product_inputs(
    features: Tensor,
    basis: Tensor,
    radial_weights: Tensor,
    *,
    symbolic: bool = False,
    deferred_autocast: bool = False,
) -> tuple[int, ...]:
    if features.ndim < 2:
        raise ValueError(f"features must have shape (..., Cin, dim_in), got {tuple(features.shape)}")
    if basis.ndim < 3:
        raise ValueError(f"basis must have shape (..., dim_in, F, dim_out), got {tuple(basis.shape)}")
    if radial_weights.ndim < 2:
        raise ValueError("radial_weights must have shape (..., Cout, Cin * F), " f"got {tuple(radial_weights.shape)}")
    _check_tensor_product_components(features, basis, radial_weights, deferred_autocast=deferred_autocast)
    prefixes = features.shape[:-2], basis.shape[:-3], radial_weights.shape[:-2]
    return broadcast_shapes(*prefixes, symbolic=symbolic)


def _check_tensor_product_components(
    features: Tensor, basis: Tensor, radial_weights: Tensor, *, deferred_autocast: bool = False
) -> None:
    if not deferred_autocast:
        _check_common_tensor_properties(features, basis, radial_weights)
    _check_contraction_dimensions(features, basis, radial_weights)


def _check_common_tensor_properties(*tensors: Tensor) -> None:
    first = tensors[0]
    if not first.is_floating_point():
        raise TypeError(f"tensors must be floating point, got {first.dtype}")
    for tensor in tensors[1:]:
        if not tensor.is_floating_point():
            raise TypeError(f"tensors must be floating point, got {tensor.dtype}")
        if tensor.dtype != first.dtype:
            raise TypeError(f"all tensors must have the same dtype, got {first.dtype} and {tensor.dtype}")
        if tensor.device != first.device:
            raise ValueError(f"all tensors must be on the same device, got {first.device} and {tensor.device}")


def _canonical_dense_tensor_product(
    features: Tensor, basis: Tensor, weights: Tensor, leading: tuple[int, ...]
) -> tuple[Tensor, Tensor, Tensor]:
    rows = prod(leading)
    ordinary = plain_tensor_call(features, basis, weights)

    def pack(value: Tensor, trailing: int) -> Tensor:
        value = resolve_neg_for_layout(value) if is_compiling() else value.resolve_neg()
        if ordinary and len(leading) == 1 and value.ndim == trailing + 1 and value.shape[0] == rows:
            return value
        return value.expand(*leading, *value.shape[-trailing:]).reshape(rows, *value.shape[-trailing:])

    return pack(features, 2), pack(basis, 3), pack(weights, 2)


def _check_contraction_dimensions(features: Tensor, basis: Tensor, radial_weights: Tensor) -> None:
    require_shape(features.shape[-1] == basis.shape[-3], "features dim_in must match basis dim_in")
    expected_width = features.shape[-2] * basis.shape[-2]
    require_shape(radial_weights.shape[-1] == expected_width, "radial_weights last dimension must equal Cin * F")
