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

from torch import Tensor
from torch.fx.experimental.symbolic_shapes import has_free_unbacked_symbols

from oops.runtime import is_compiling, is_external_fake, require_same_device

from .autocast import _deferred_autocast_dtype, _prepare_native_autocast_operands
from .dynamic import _crop_basis_before_autocast, _equivariant_tensor_product_dynamic
from .instructions import TensorProductInstruction, degree_dimension
from .layout import _check_common_tensor_properties
from .native import _equivariant_tensor_product_native
from .native_plan import _resolve_path


def equivariant_tensor_product(
    features: Tensor,
    basis: Tensor,
    weights: Tensor,
    instructions: Sequence[TensorProductInstruction],
    *,
    output_channels: int | None = None,
    output_dim: int | None = None,
) -> Tensor:
    r"""Sum instruction-selected tensor products.

    Args:
        features: Floating packed features shaped ``(..., Cin_total, dim_in_max)``.
        basis: Floating packed basis shaped
            ``(..., dim_in_max, F_total, dim_out_max)``.
        weights: Floating radial weights shaped ``(..., Cout_total, W_total)``.
        instructions: Non-empty sequence of path descriptors selecting input
            channels, basis and weight slices, representation degrees, and output
            channels.
        output_channels: Output channel count. Defaults to ``weights.shape[-2]``.
            Each nonempty instruction output slice must be backed by weight rows.
            Unselected output channels require no weight rows.
        output_dim: Output representation width. Defaults to the largest
            ``2 * degree_out + 1`` selected by an instruction; it cannot be smaller.

    Returns:
        Tensor shaped ``(..., output_channels, output_dim)`` on the shared input
        device, with broadcast leading dimensions and the prepared operand dtype.
        Paths add into their selected output blocks; unselected entries are zero.

    Raises:
        ValueError: Devices, ranks, degrees, slice bounds, contraction dimensions,
            output widths, or the instruction sequence are invalid.
        TypeError: Degrees are not integers, operands are not floating point,
            or operand dtypes disagree outside supported CUDA autocast.
        RuntimeError: Leading dimensions cannot broadcast or PyTorch cannot execute
            the requested floating dtype.

    Notes:
        Each path applies the weighted tensor-product equation to its selected
        blocks, using the first ``2 * degree_in + 1`` input components and first
        ``2 * degree_out + 1`` output components. Overlapping output paths sum.
        Leading dimensions follow PyTorch broadcasting rules.

        Forward and first-order reverse mode support fullgraph compilation with
        varying leading sizes and fixed instruction and feature dimensions.
        CPU, float64, non-contiguous inputs, forward-mode AD, and higher-order
        reverse mode are supported through PyTorch operations. Outside autocast,
        operands share a floating dtype. CUDA float16 or bfloat16 autocast casts
        eligible operands to the target dtype through differentiable casts, so
        float32 leaves retain float32 gradients. Contraction precision follows the relevant PyTorch matmul settings.
        Floating-point summation may differ across supported layouts.

    Examples:
        >>> import torch
        >>> from oops import TensorProductInstruction, equivariant_tensor_product
        >>> features = torch.ones(2, 1, 1)
        >>> basis = torch.ones(2, 1, 1, 1)
        >>> weights = torch.full((2, 1, 1), 3.0)
        >>> instructions = [TensorProductInstruction(0, 0)]
        >>> equivariant_tensor_product(features, basis, weights, instructions).tolist()
        [[[3.0]], [[3.0]]]
    """
    if features.ndim < 2:
        raise ValueError(f"features must have shape (..., Cin, dim), got {tuple(features.shape)}")
    if basis.ndim < 3:
        raise ValueError(f"basis must have shape (..., dim_in, F, dim_out), got {tuple(basis.shape)}")
    if weights.ndim < 2:
        raise ValueError(f"weights must have shape (..., Cout, W), got {tuple(weights.shape)}")
    if not instructions:
        raise ValueError("instructions must contain at least one path")
    require_same_device("equivariant_tensor_product", features, basis, weights)
    operands = features, basis, weights
    symbolic = (is_compiling() or any(is_external_fake(value) for value in operands)) and any(
        has_free_unbacked_symbols(value) for value in operands
    )
    if output_channels is None:
        output_channels = weights.shape[-2]
    prepared_dtype = None if symbolic else _deferred_autocast_dtype(*operands, symbolic=True)
    basis_origin = 0
    if prepared_dtype is None:
        if symbolic:
            for instruction in instructions:
                _resolve_path(output_channels, features.shape, basis.shape, weights.shape, instruction, 0)
            basis, basis_origin = _crop_basis_before_autocast(features, basis, weights, instructions)
        features, basis, weights = _prepare_native_autocast_operands(features, basis, weights)
        _check_common_tensor_properties(features, basis, weights)

    max_output_dim = max(degree_dimension(instruction.degree_out) for instruction in instructions)
    if output_dim is None:
        output_dim = max_output_dim
    if output_dim < max_output_dim:
        raise ValueError(f"output_dim must be at least {max_output_dim}, got {output_dim}")

    if symbolic:
        return _equivariant_tensor_product_dynamic(
            features,
            basis,
            weights,
            instructions,
            output_channels=output_channels,
            output_dim=output_dim,
            basis_origin=basis_origin,
        )
    return _equivariant_tensor_product_native(
        features,
        basis,
        weights,
        instructions,
        output_channels=output_channels,
        output_dim=output_dim,
        prepared_dtype=prepared_dtype,
    )
