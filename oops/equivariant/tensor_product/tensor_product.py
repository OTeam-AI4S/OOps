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

from math import sqrt

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import has_free_unbacked_symbols

from oops.runtime import (
    broadcast_shapes,
    forward_mode_active,
    functorch_transforms_active,
    is_tracing,
    prepare_cuda_autocast_operands,
    require_same_device,
    require_shape_match,
    unsupported,
)

from .autocast import _cpu_autocast_dtype
from .layout import _check_common_tensor_properties, _connection, _irrep_factor
from .native import _coupling_tensor_product_native
from .triton.coupling_ops import supports_coupling_tensor_product, triton_coupling_tensor_product
from .triton.dense_generic import _dense_precision


def tensor_product(
    left: Tensor,
    right: Tensor,
    coefficients: Tensor,
    *,
    connection_mode: str,
    weights: Tensor | None = None,
    normalization: str = "component",
) -> Tensor:
    r"""Couple two blocks of real irreducible representations along one path.

    Args:
        left: First input of shape ``(..., U, I)``.
        right: Second input of shape ``(..., V, J)``.
        coefficients: Unit-norm real coupling block of shape ``(I, J, K)`` as
            returned by ``clebsch_gordan``.
        connection_mode: Channel indices for the left input, right input and
            output. The modes ``uuw`` and ``uuu`` require ``U == V``.
        weights: Optional path weights with broadcastable leading dimensions.
            The trailing shape is ``(U, V, W)`` for ``uvw``, ``(U, V)`` for
            ``uvu``, ``uvv`` or ``uvuv``, ``(U, W)`` for ``uuw``, and ``(U,)``
            for ``uuu``. Only ``uvw`` requires weights.
        normalization: Representation normalization. ``"component"`` scales the
            coupling by ``sqrt(K)``, ``"norm"`` by ``sqrt(I * J)``, and ``"none"``
            leaves it unchanged. Use ``"none"`` when applying a ``TensorProductPlan`` path weight.

    Returns:
        Coupled features shaped ``(..., channels, K)``. The output has ``W``
        channels for ``uvw`` and ``uuw`` (one for unweighted ``uuw``), ``U`` for
        ``uvu`` and ``uuu``, ``V`` for ``uvv``, or ``U * V`` in row-major order
        for ``uvuv``.

    Raises:
        ValueError: Devices, dimensions, connection mode or normalization disagree.
        TypeError: Operands do not share a floating dtype outside CUDA autocast.
        RuntimeError: Leading dimensions cannot broadcast.
        OOpsUnsupportedError: Unsupported CUDA layout/dtype or precision state mismatch.

    Examples:
        >>> import torch
        >>> from oops import clebsch_gordan, tensor_product
        >>> y = torch.ones(1, 1)
        >>> tensor_product(y, y, clebsch_gordan(0, 0, 0), connection_mode="uuu")
        tensor([[1.]])
    """
    operands = (left, right, coefficients) if weights is None else (left, right, coefficients, weights)
    require_same_device("tensor_product", *operands)
    prepared = prepare_cuda_autocast_operands(left, operands)
    _check_common_tensor_properties(*prepared)
    cpu_dtype = _cpu_autocast_dtype(left)
    if cpu_dtype is not None and left.dtype != torch.float64:
        prepared = tuple(value.to(cpu_dtype) for value in prepared)
    left, right, coefficients = prepared[:3]
    weights = None if weights is None else prepared[3]
    if left.ndim < 2 or right.ndim < 2 or coefficients.ndim != 3:
        raise ValueError("tensor_product requires left(..., U, I), right(..., V, J) and coefficients(I, J, K)")
    left_channels, left_dim = left.shape[-2:]
    right_channels, right_dim = right.shape[-2:]
    output_dim = coefficients.shape[-1]
    require_shape_match(
        coefficients.shape[:2],
        (left_dim, right_dim),
        "coefficient axes must match the input representations",
    )
    weight_channels = weights.shape[-1] if weights is not None and weights.ndim else None
    weight_shape, output_channels, _ = _connection(connection_mode, left_channels, right_channels, weight_channels)
    if weights is not None:
        require_shape_match(
            weights.shape[-len(weight_shape) :],
            weight_shape,
            f"{connection_mode} weight channels must match inputs",
        )
    scale = 1.0 if normalization == "none" else sqrt(_irrep_factor(normalization, left_dim, right_dim, output_dim))

    active_operands = (left, right, coefficients) if weights is None else (left, right, coefficients, weights)
    symbolic = is_tracing(*active_operands) and any(has_free_unbacked_symbols(operand) for operand in active_operands)
    prefixes = (
        (left.shape[:-2], right.shape[:-2])
        if weights is None
        else (left.shape[:-2], right.shape[:-2], weights.shape[: -len(weight_shape)])
    )
    leading = broadcast_shapes(*prefixes, symbolic=symbolic) if symbolic else tuple(torch.broadcast_shapes(*prefixes))

    if left.is_cuda:
        if not supports_coupling_tensor_product(left, right, coefficients, weights):
            raise unsupported(
                "tensor_product",
                "requires strided CUDA float16, bfloat16, float32, or float64 tensors",
                dtype=left.dtype,
            )
        if not symbolic and not functorch_transforms_active() and not forward_mode_active(*active_operands):
            resolved_precision = _dense_precision(left)
            if resolved_precision is None:
                raise unsupported(
                    "tensor_product",
                    "requires CUDA float16, bfloat16, float32, or float64 tensors",
                    dtype=left.dtype,
                )
            input_precision, native_matmul_state = resolved_precision
            triton_scale = (
                1.0
                if normalization == "none"
                else sqrt(int(_irrep_factor(normalization, left_dim, right_dim, output_dim)))
            )
            return triton_coupling_tensor_product(
                left,
                right,
                coefficients,
                connection_mode=connection_mode,
                weights=weights,
                scale=triton_scale,
                input_precision=input_precision,
                native_matmul_state=native_matmul_state,
                leading=leading,
                output_channels=output_channels,
            )

    return _coupling_tensor_product_native(
        left,
        right,
        coefficients,
        connection_mode=connection_mode,
        weights=weights,
        scale=scale,
        symbolic=symbolic,
        leading=leading,
    )
