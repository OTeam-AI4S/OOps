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

from numbers import Real
from sys import float_info

import torch
import torch.autograd.forward_ad as forward_ad
from danling.tensors import NestedTensor
from torch import Tensor

from oops.runtime import (
    plain_tensor_call,
    require_nonnegative_real,
    require_same_device,
    require_shape,
    require_strided,
    unsupported,
)

from .native import _indexed_distance_native, _indexed_distance_with_gradient_native
from .triton import triton_indexed_distance, triton_indexed_distance_with_gradient

_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _validate_indexed_distance(
    operator: str,
    coordinates: Tensor,
    index: Tensor,
    minimum: float,
) -> float:
    if (
        type(index) is Tensor
        and (type(minimum) is float or type(minimum) is int)
        and forward_ad._current_level < 0
        and plain_tensor_call(coordinates, index)
    ):
        minimum_value = float(minimum)
        if (
            0.0 <= minimum_value <= float_info.max
            and not coordinates.is_nested
            and not index.is_nested
            and coordinates.layout is torch.strided
            and index.layout is torch.strided
            and coordinates.ndim >= 2
            and coordinates.shape[-1] == 3
            and index.ndim == 2
            and index.shape[0] == 2
            and (index.dtype is torch.int64 or index.dtype is torch.int32)
            and coordinates.dtype in _DTYPES
            and (coordinates.is_cuda or coordinates.device.type == "cpu")
            and coordinates.device == index.device
        ):
            return minimum_value

    operands = (coordinates, index)
    if not all(isinstance(value, Tensor) for value in operands):
        raise TypeError(f"{operator} operands must be tensors")
    if isinstance(minimum, bool) or not isinstance(minimum, Real):
        raise TypeError(f"{operator} minimum must be a real scalar")
    minimum_value = require_nonnegative_real(minimum, f"{operator} minimum must be finite and non-negative")
    if any(isinstance(value, NestedTensor) or value.is_nested for value in operands):
        raise unsupported(operator, "requires strided tensor operands")
    require_strided(operator, *operands)
    if coordinates.ndim < 2:
        raise ValueError(f"{operator} coordinates must have shape (..., atoms, 3)")
    require_shape(coordinates.shape[-1] == 3, f"{operator} coordinates must have final coordinate width three")
    if index.ndim != 2:
        raise ValueError(f"{operator} index must have shape (2, edges)")
    require_shape(index.shape[0] == 2, f"{operator} index must have two rows")
    if index.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{operator} index must use int32 or int64")
    if coordinates.dtype not in _DTYPES:
        raise unsupported(operator, "requires float16/bfloat16/float32/float64 coordinates")
    if coordinates.device.type not in ("cpu", "cuda"):
        raise unsupported(operator, "requires CPU or CUDA coordinates")
    require_same_device(operator, coordinates, index)
    return minimum_value


def indexed_distance(
    coordinates: Tensor,
    index: Tensor,
    *,
    minimum: float = 0.0,
) -> Tensor:
    r"""Compute Euclidean distances between coordinate pairs selected by ``index``.

    Args:
        coordinates: Dense strided CPU or CUDA float16, bfloat16, float32, or
            float64 coordinates with shape ``(..., A, 3)``.
        index: Same-device strided int32 or int64 pair indices with shape
            ``(2, E)``. Row 0 selects the first endpoint and row 1 the second;
            values must lie in ``[0, A)`` as a caller precondition.
        minimum: Finite non-negative real scalar lower bound applied after the
            Euclidean norm.

    Returns:
        Distances with shape ``(..., E)`` in the coordinate dtype and device.

    Raises:
        TypeError: An operand is not a tensor or ``minimum`` is not a real
            scalar.
        ValueError: Shapes, index dtype, devices, or ``minimum`` violate the
            contract.
        OOpsUnsupportedError: Coordinate dtype, device, storage layout, nested
            operands, or strict deterministic nonempty CUDA backward is
            unsupported.

    Notes:
        Arithmetic runs in float64 for float64 coordinates and float32
        otherwise, with output storage cast to the coordinate dtype. The norm
        is computed from the endpoint displacement and then clamped below by
        ``minimum`` with PyTorch ``clamp_min`` semantics; coincident endpoints
        contribute zero when they are not clamped, while a raw distance equal
        to a positive ``minimum`` remains differentiable. Strided operands,
        leading axes, and empty leading, atom, or edge axes are supported.
        Indices are never synchronized to host for bounds checks; out-of-range
        indices are outside the contract. First-order reverse-mode autograd
        differentiates coordinates at both endpoints; on CUDA, backward uses
        floating-point atomics so strict deterministic mode rejects nonempty
        backward (warn-only mode warns) and higher-order reverse mode is
        unsupported. CUDA autocast preserves the coordinate dtype. Full-graph
        compilation and FakeTensor metadata are supported.

    Examples:
        >>> import torch
        >>> from oops import indexed_distance
        >>> coordinates = torch.tensor([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]])
        >>> index = torch.tensor([[0], [1]])
        >>> assert indexed_distance(coordinates, index).tolist() == [5.0]
    """
    minimum_value = _validate_indexed_distance("indexed_distance", coordinates, index, minimum)
    if coordinates.is_cuda:
        return triton_indexed_distance(coordinates, index, minimum_value)
    return _indexed_distance_native(coordinates, index, minimum_value)


def indexed_distance_with_gradient(
    coordinates: Tensor,
    index: Tensor,
    *,
    minimum: float = 0.0,
) -> tuple[Tensor, Tensor]:
    r"""Compute indexed Euclidean distances and their analytic endpoint derivatives.

    Args:
        coordinates: Dense strided CPU or CUDA float16, bfloat16, float32, or
            float64 coordinates with shape ``(..., A, 3)``.
        index: Same-device strided int32 or int64 pair indices with shape
            ``(2, E)``. Row 0 selects the first endpoint and row 1 the second;
            values must lie in ``[0, A)`` as a caller precondition.
        minimum: Finite non-negative real scalar lower bound applied after the
            Euclidean norm.

    Returns:
        Tuple ``(distance, gradient)`` where ``distance`` has shape ``(..., E)``
        and ``gradient`` has shape ``(..., 2, E, 3)``, both in the coordinate
        dtype and device. ``gradient[..., 0, :, :]`` is the derivative with
        respect to the first endpoint and ``gradient[..., 1, :, :]`` its
        negation for the second endpoint.

    Raises:
        TypeError: An operand is not a tensor or ``minimum`` is not a real
            scalar.
        ValueError: Shapes, index dtype, devices, or ``minimum`` violate the
            contract.
        OOpsUnsupportedError: Coordinate dtype, device, storage layout, nested
            operands, or strict deterministic nonempty CUDA backward is
            unsupported.

    Notes:
        This matches the PyTorch reference semantics: arithmetic runs in
        float64 for float64 coordinates and float32 otherwise, with storage
        cast to the coordinate dtype. The derivative is the unit displacement
        direction when the raw distance is strictly positive and greater than
        or equal to ``minimum``; all other edges, including coincident pairs
        and pairs clamped strictly below ``minimum``, have zero endpoint
        gradients. A raw distance equal to a positive ``minimum`` retains its
        unit direction. The gradient is stacked as ``(direction, -direction)``
        along the penultimate coordinate-order axis. Strided operands,
        leading axes, empty axes, and CUDA autocast are supported. Both
        returned tensors participate in first-order reverse-mode autograd; on
        CUDA, backward uses floating-point atomics so strict deterministic mode
        rejects nonempty backward (warn-only mode warns) and higher-order
        reverse mode is unsupported. Full-graph compilation and FakeTensor
        metadata are supported.

    Examples:
        >>> import torch
        >>> from oops import indexed_distance_with_gradient
        >>> coordinates = torch.tensor([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]])
        >>> distance, gradient = indexed_distance_with_gradient(coordinates, torch.tensor([[0], [1]]))
        >>> assert distance.tolist() == [5.0] and gradient.shape == (2, 1, 3)
    """
    minimum_value = _validate_indexed_distance("indexed_distance_with_gradient", coordinates, index, minimum)
    if coordinates.is_cuda:
        return triton_indexed_distance_with_gradient(coordinates, index, minimum_value)
    return _indexed_distance_with_gradient_native(coordinates, index, minimum_value)
