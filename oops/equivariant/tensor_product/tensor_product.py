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

from oops.runtime import prepare_cuda_autocast_operands, require_same_device, require_shape, require_shape_match

from .autocast import _cpu_autocast_dtype
from .layout import _check_common_tensor_properties
from .weighted_tensor_product import weighted_tensor_product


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
            leaves it unchanged. Cross-path normalization belongs to the caller.

    Returns:
        Coupled features shaped ``(..., channels, K)``. The output has ``W``
        channels for ``uvw`` and ``uuw`` (one for unweighted ``uuw``), ``U`` for
        ``uvu`` and ``uuu``, ``V`` for ``uvv``, or ``U * V`` in row-major order
        for ``uvuv``.

    Raises:
        ValueError: Devices, dimensions, connection mode or normalization disagree.
        TypeError: Operands do not share a floating dtype outside CUDA autocast.
        RuntimeError: Leading dimensions cannot broadcast.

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
    u, i = left.shape[-2:]
    v, j = right.shape[-2:]
    require_shape_match(coefficients.shape[:2], (i, j), "coefficient axes must match the input representations")
    _check_channels(connection_mode, u, v, weights)

    if normalization == "component":
        coefficients = coefficients * sqrt(coefficients.shape[-1])
    elif normalization == "norm":
        coefficients = coefficients * sqrt(i * j)
    elif normalization != "none":
        raise ValueError("normalization must be 'component', 'norm', or 'none'")

    if connection_mode in ("uvw", "uvuv"):
        basis = torch.einsum("...vj,ijk->...ivk", right, coefficients)
        if connection_mode == "uvw":
            if weights is None:
                raise ValueError("uvw requires weights")
            return weighted_tensor_product(left, basis, weights.movedim(-1, -3).flatten(-2))
        output = torch.einsum("...ui,...ivk->...uvk", left, basis)
        if weights is not None:
            output = output * weights.unsqueeze(-1)
        return output.flatten(-3, -2)

    if connection_mode == "uvu":
        right = right.sum(-2, keepdim=True) if weights is None else weights @ right
    elif connection_mode == "uvv":
        left = left.sum(-2, keepdim=True) if weights is None else weights.mT @ left
    products = left.unsqueeze(-1) * right.unsqueeze(-2)
    output = products.flatten(-2) @ coefficients.flatten(0, 1)
    if connection_mode == "uuw":
        return output.sum(-2, keepdim=True) if weights is None else weights.mT @ output
    if connection_mode == "uuu" and weights is not None:
        return output * weights.unsqueeze(-1)
    return output


def _check_channels(mode: str, u: int, v: int, weights: Tensor | None) -> None:
    if mode not in ("uvw", "uvu", "uvv", "uuw", "uuu", "uvuv"):
        raise ValueError(f"unknown connection mode {mode!r}")
    if mode in ("uuw", "uuu"):
        require_shape(u == v, f"{mode} requires equal input channel counts")
    if weights is None:
        return
    inputs = (u,) if mode in ("uuw", "uuu") else (u, v)
    trailing = len(inputs) + int(mode.endswith("w"))
    if weights.ndim < trailing:
        raise ValueError(f"{mode} requires at least {trailing} weight axes")
    require_shape_match(weights.shape[-trailing:][: len(inputs)], inputs, f"{mode} weight channels must match inputs")
