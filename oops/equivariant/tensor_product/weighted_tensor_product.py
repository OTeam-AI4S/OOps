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
from torch.fx.experimental.symbolic_shapes import has_free_unbacked_symbols

from oops.runtime import (
    STANDARD_FLOAT_DTYPES,
    forward_mode_active,
    functorch_transforms_active,
    is_tracing,
    require_same_device,
    unsupported,
)

from .autocast import _deferred_autocast_dtype, _prepare_native_autocast_operands
from .dense import _weighted_tensor_product_dense
from .layout import _check_tensor_product_inputs
from .native import _weighted_tensor_product_native
from .native_dynamic import _weighted_tensor_product_native_dynamic
from .triton.dense_generic import _dense_precision


def weighted_tensor_product(features: Tensor, basis: Tensor, radial_weights: Tensor) -> Tensor:
    r"""Contract features with a basis tensor and radial mixing weights.

    Args:
        features: Floating tensor shaped ``(..., Cin, dim_in)``.
        basis: Floating tensor shaped ``(..., dim_in, F, dim_out)``.
        radial_weights: Floating tensor shaped ``(..., Cout, Cin * F)``. Flatten
            weights shaped ``(..., Cout, Cin, F)`` over their last two axes first.

    Returns:
        Tensor shaped ``(..., Cout, dim_out)`` on the shared input device, with
        broadcast leading dimensions and the prepared operand dtype.

    Raises:
        ValueError: Devices, ranks, or contraction dimensions disagree.
        TypeError: Operands are not floating point or their dtypes disagree outside
            supported CUDA autocast.
        RuntimeError: Leading dimensions cannot broadcast or PyTorch cannot execute
            the requested floating dtype.
        OOpsUnsupportedError: A captured CUDA contraction precision no longer
            matches the active precision policy, or an unsupported CUDA layout
            or dtype is requested.

    Notes:
        The equation is ``output[..., o, d] = sum_{c,i,f} features[..., c,i] *
        basis[..., i,f,d] * radial_weights[..., o,c*F+f]``. Leading dimensions
        follow PyTorch broadcasting rules. Strided inputs, scalar representations,
        and empty contraction axes are supported. CPU inputs, forward-mode AD,
        functorch transforms, and higher-order reverse mode are supported through
        PyTorch operations; standard CUDA forward and first-order reverse mode
        execute through a unified single-kernel Triton backend across float16,
        bfloat16, float32, and float64.

        Outside autocast, all operands share a floating dtype. CUDA float16 or
        bfloat16 autocast casts eligible operands to the region's target dtype
        through differentiable casts, preserving gradients to float32 leaves.
        Contraction precision follows the relevant PyTorch matmul settings.
        Floating-point rounding may differ across supported layouts.
        Forward and first-order reverse mode support dynamic fullgraph over
        leading and contraction dimensions.

    Examples:
        >>> import torch
        >>> from oops import weighted_tensor_product
        >>> features = torch.ones(2, 1, 1)
        >>> basis = torch.ones(2, 1, 1, 1)
        >>> radial_weights = torch.full((2, 1, 1), 3.0)
        >>> weighted_tensor_product(features, basis, radial_weights).tolist()
        [[[3.0]], [[3.0]]]
    """
    require_same_device("weighted_tensor_product", features, basis, radial_weights)
    operands = features, basis, radial_weights
    symbolic = is_tracing(*operands) and any(has_free_unbacked_symbols(value) for value in operands)
    if features.is_cuda and any(value.layout is not torch.strided for value in operands):
        raise unsupported(
            "weighted_tensor_product",
            "requires strided CUDA tensors",
            layout=(features.layout, basis.layout, radial_weights.layout),
        )
    use_triton = features.is_cuda and not functorch_transforms_active() and not forward_mode_active(*operands)
    if use_triton:
        prepared_dtype = _deferred_autocast_dtype(*operands, symbolic=symbolic)
        if prepared_dtype is not None:
            leading = _check_tensor_product_inputs(*operands, symbolic=symbolic, deferred_autocast=True)
            precisions = _dense_precision(features, prepared_dtype=prepared_dtype)
            if precisions is None:
                raise unsupported(
                    "weighted_tensor_product",
                    "requires CUDA float16, bfloat16, float32, or float64 tensors",
                    dtype=prepared_dtype,
                )
            precision, state = precisions
            return _weighted_tensor_product_dense(
                *operands, precision, state, leading, symbolic=symbolic, prepared_dtype=prepared_dtype
            )

    operands = _prepare_native_autocast_operands(*operands)
    leading = _check_tensor_product_inputs(*operands, symbolic=symbolic)
    if features.is_cuda and operands[0].dtype not in (*STANDARD_FLOAT_DTYPES, torch.float64):
        raise unsupported(
            "weighted_tensor_product",
            "requires CUDA float16, bfloat16, float32, or float64 tensors",
            dtype=operands[0].dtype,
        )
    if use_triton:
        precisions = _dense_precision(operands[0])
        if precisions is None:
            raise unsupported(
                "weighted_tensor_product",
                "requires CUDA float16, bfloat16, float32, or float64 tensors",
                dtype=operands[0].dtype,
            )
        precision, state = precisions
        return _weighted_tensor_product_dense(*operands, precision, state, leading, symbolic=symbolic)
    if symbolic:
        return _weighted_tensor_product_native_dynamic(*operands, leading=leading)
    return _weighted_tensor_product_native(*operands)
