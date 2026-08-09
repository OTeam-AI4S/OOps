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

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import HALF_DTYPES, is_compiling, resolve_neg_for_layout

from .adjoint import _empty_tensor_product_output
from .autocast import _cpu_autocast_dtype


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
