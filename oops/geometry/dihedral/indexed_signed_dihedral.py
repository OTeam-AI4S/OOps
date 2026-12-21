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

from .native import _indexed_signed_dihedral_native, _indexed_signed_dihedral_with_gradient_native
from .triton import triton_indexed_signed_dihedral, triton_indexed_signed_dihedral_with_gradient

_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _validate_indexed_dihedral(
    operator: str,
    coordinates: Tensor,
    index: Tensor,
    eps: float,
) -> float:
    if (
        type(index) is Tensor
        and (type(eps) is float or type(eps) is int)
        and forward_ad._current_level < 0
        and plain_tensor_call(coordinates, index)
    ):
        eps_value = float(eps)
        if (
            0.0 <= eps_value <= float_info.max
            and not coordinates.is_nested
            and not index.is_nested
            and coordinates.layout is torch.strided
            and index.layout is torch.strided
            and coordinates.ndim >= 2
            and coordinates.shape[-1] == 3
            and index.ndim == 2
            and index.shape[0] == 4
            and (index.dtype is torch.int64 or index.dtype is torch.int32)
            and coordinates.dtype in _DTYPES
            and (coordinates.is_cuda or coordinates.device.type == "cpu")
            and coordinates.device == index.device
        ):
            return eps_value

    operands = (coordinates, index)
    if not all(isinstance(value, Tensor) for value in operands):
        raise TypeError(f"{operator} operands must be tensors")
    if isinstance(eps, bool) or not isinstance(eps, Real):
        raise TypeError(f"{operator} eps must be a real scalar")
    eps_value = require_nonnegative_real(eps, f"{operator} eps must be finite and non-negative")
    if any(isinstance(value, NestedTensor) or value.is_nested for value in operands):
        raise unsupported(operator, "requires strided tensor operands")
    require_strided(operator, *operands)
    if coordinates.ndim < 2:
        raise ValueError(f"{operator} coordinates must have shape (..., atoms, 3)")
    require_shape(coordinates.shape[-1] == 3, f"{operator} coordinates must have final coordinate width three")
    if index.ndim != 2:
        raise ValueError(f"{operator} index must have shape (4, edges)")
    require_shape(index.shape[0] == 4, f"{operator} index must have four rows")
    if index.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{operator} index must use int32 or int64")
    if coordinates.dtype not in _DTYPES:
        raise unsupported(operator, "requires float16/bfloat16/float32/float64 coordinates")
    if coordinates.device.type not in ("cpu", "cuda"):
        raise unsupported(operator, "requires CPU or CUDA coordinates")
    require_same_device(operator, coordinates, index)
    return eps_value


def indexed_signed_dihedral(
    coordinates: Tensor,
    index: Tensor,
    *,
    eps: float = 1e-8,
) -> Tensor:
    r"""Compute signed dihedral angles from four-row coordinate indices.

    Args:
        coordinates: Dense strided CPU or CUDA float16, bfloat16, float32, or
            float64 coordinates with shape ``(..., A, 3)``.
        index: Same-device strided int32 or int64 indices with shape ``(4, E)``.
            Rows select the four points of each dihedral; values must lie in
            ``[0, A)`` as a caller precondition.
        eps: Finite non-negative real scalar added to the squared central-bond
            length before the square root.

    Returns:
        Signed dihedral angles with shape ``(..., E)`` in radians and the
        coordinate dtype and device, following the IUPAC sign convention.

    Raises:
        TypeError: An operand is not a tensor or ``eps`` is not a real scalar.
        ValueError: Shapes, index dtype, devices, or ``eps`` violate the
            contract.
        OOpsUnsupportedError: Coordinate dtype, device, storage layout, nested
            operands, or strict deterministic nonempty CUDA backward is
            unsupported.

    Notes:
        Arithmetic runs in float64 for float64 coordinates and float32
        otherwise, with output storage cast to the coordinate dtype. The
        central-bond axis is divided by ``sqrt(|middle|^2 + eps)`` rather than
        by the unsmoothed norm, matching the stabilized OFoldX ``dihedral_angle``
        semantics; both outer bonds are projected onto the plane normal to that
        axis and the angle is ``atan2`` of their cross and dot products. With
        ``eps > 0`` a zero-length central bond uses a zero axis without
        division by zero, while ``eps = 0`` leaves the reference's undefined
        cases. Strided operands, leading axes, and empty leading, atom, or edge
        axes are supported. First-order reverse-mode autograd follows the
        stabilized projection; degenerate configurations with vanishing plane
        area retain the reference's ordinary undefined derivatives, and on CUDA
        backward uses floating-point atomics so strict deterministic mode
        rejects nonempty backward (warn-only mode warns) and higher-order
        reverse mode is unsupported. CUDA autocast preserves the coordinate
        dtype. Full-graph compilation and FakeTensor metadata are supported.

    Examples:
        >>> import torch
        >>> from oops import indexed_signed_dihedral
        >>> coordinates = torch.tensor(
        ...     [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]
        ... )
        >>> index = torch.tensor([[0], [1], [2], [3]])
        >>> assert abs(indexed_signed_dihedral(coordinates, index).item() - 1.5707963267948966) < 1e-6
    """
    eps_value = _validate_indexed_dihedral("indexed_signed_dihedral", coordinates, index, eps)
    if coordinates.is_cuda:
        return triton_indexed_signed_dihedral(coordinates, index, eps_value)
    return _indexed_signed_dihedral_native(coordinates, index, eps_value)


def indexed_signed_dihedral_with_gradient(
    coordinates: Tensor,
    index: Tensor,
    *,
    eps: float = 1e-8,
) -> tuple[Tensor, Tensor]:
    r"""Compute indexed signed dihedrals and their analytic gradients for all four atoms.

    Args:
        coordinates: Dense strided CPU or CUDA float16, bfloat16, float32, or
            float64 coordinates with shape ``(..., A, 3)``.
        index: Same-device strided int32 or int64 indices with shape ``(4, E)``.
            Rows select the four points of each dihedral; values must lie in
            ``[0, A)`` as a caller precondition.
        eps: Finite non-negative real scalar added to the squared central-bond
            length before the square root.

    Returns:
        Tuple ``(angle, gradient)`` where ``angle`` has shape ``(..., E)`` in
        radians and ``gradient`` has shape ``(..., 4, E, 3)``. Both follow the
        coordinate dtype and device. Gradient slots correspond in order to
        the first, second, third, and fourth selected atoms.

    Raises:
        TypeError: An operand is not a tensor or ``eps`` is not a real scalar.
        ValueError: Shapes, index dtype, devices, or ``eps`` violate the
            contract.
        OOpsUnsupportedError: Coordinate dtype, device, storage layout, nested
            operands, or strict deterministic nonempty CUDA backward is
            unsupported.

    Notes:
        This matches the OFoldX ``indexed_signed_dihedral_with_gradient``
        analytic semantics, computed in float64 for float64 coordinates and
        float32 otherwise with storage cast to the coordinate dtype. The
        central axis uses the stabilized norm ``sqrt(|middle|^2 + eps)``; the
        derivative chain differentiates that projection, so the usual
        unit-axis dihedral derivative does not apply when ``eps > 0``. The
        ``cosine^2 + sine^2`` denominator is not stabilized, so degenerate
        configurations with zero projected area retain the reference's
        undefined NaN gradients. Strided operands, leading axes, empty axes,
        and CUDA autocast are supported. Both returned tensors participate in
        first-order reverse-mode autograd; on CUDA, backward uses
        floating-point atomics so strict deterministic mode rejects nonempty
        backward (warn-only mode warns) and higher-order reverse mode is
        unsupported. Full-graph compilation and FakeTensor metadata are
        supported.

    Examples:
        >>> import torch
        >>> from oops import indexed_signed_dihedral_with_gradient
        >>> coordinates = torch.tensor(
        ...     [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]
        ... )
        >>> index = torch.tensor([[0], [1], [2], [3]])
        >>> angle, gradient = indexed_signed_dihedral_with_gradient(coordinates, index)
        >>> assert angle.shape == (1,) and gradient.shape == (4, 1, 3)
    """
    eps_value = _validate_indexed_dihedral("indexed_signed_dihedral_with_gradient", coordinates, index, eps)
    if coordinates.is_cuda:
        return triton_indexed_signed_dihedral_with_gradient(coordinates, index, eps_value)
    return _indexed_signed_dihedral_with_gradient_native(coordinates, index, eps_value)
