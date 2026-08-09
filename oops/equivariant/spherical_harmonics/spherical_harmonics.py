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

from oops.runtime import (
    STANDARD_FLOAT_DTYPES,
    functorch_transforms_active,
    is_tracing,
    require_integer,
    require_no_forward_mode,
    require_shape,
    unsupported,
)

from . import triton as _triton_equivariant
from .native import _spherical_harmonics_native

_SUPPORTED_NORMALIZATIONS = {"integral", "component", "norm"}
_SUPPORTED_CPU_DTYPES = (*STANDARD_FLOAT_DTYPES, torch.float64)


def spherical_harmonics(
    vectors: Tensor,
    max_degree: int,
    *,
    normalize: bool = True,
    normalization: str = "integral",
    eps: float = 1e-12,
    return_list: bool = False,
) -> Tensor | list[Tensor]:
    r"""Compute real spherical harmonics for degrees zero through ``max_degree``.

    Args:
        vectors: CPU or CUDA float16, bfloat16, float32, or float64 tensor
            shaped ``(..., 3)``.
            Strided views are accepted.
        max_degree: Nonnegative maximum degree.
        normalize: Normalize each vector before evaluating the harmonics.
        normalization: ``"integral"``, ``"component"``, or ``"norm"``, following
            e3nn's real spherical-harmonic conventions.
        eps: Lower bound on vector length when ``normalize=True``.
        return_list: Return separate tensors for each degree instead of one
            concatenated tensor.

    Returns:
        Harmonics on the input device and in its dtype, shaped
        ``(..., (max_degree + 1)**2)``, including empty vector axes. With ``return_list=True``,
        returns ``max_degree + 1`` tensors whose final widths are ``2 * degree + 1``.

    Raises:
        ValueError: The final vector width, maximum degree, or normalization name is invalid.
        TypeError: The vectors are not floating point.
        OOpsUnsupportedError: Device, dtype, layout, or forward-mode differentiation is
            unsupported.

    Notes:
        Arithmetic uses at least float32 (and float64 for float64 inputs) before
        rounding to the input dtype. CUDA autocast preserves the input and output
        dtype. The degree blocks use e3nn's real basis order. Relative to integral
        normalization, component normalization multiplies every degree by
        ``sqrt(4*pi)``; norm normalization multiplies degree ``l`` by
        ``sqrt(4*pi / (2*l + 1))``.

        Normalization evaluates ``v / max(norm(v), eps)``. Reverse mode
        differentiates that clamped map, including its ``1 / eps`` branch below the
        clamp. Higher-order reverse-mode derivatives use the same normalization.
        Forward-mode differentiation is unsupported.
        CUDA float16, bfloat16, float32, and float64 forward and first-order reverse
        mode support ``torch.compile(fullgraph=True, dynamic=True)`` over the vector
        count, including data-dependent lengths. CPU inputs use PyTorch operations.

    Examples:
        >>> import torch
        >>> from oops import spherical_harmonics
        >>> vectors = torch.tensor([[1.0, 0.0, 0.0]])
        >>> spherical_harmonics(vectors, max_degree=1, normalization="norm").tolist()
        [[1.0, 1.0, 0.0, 0.0]]
        >>> by_degree = spherical_harmonics(vectors, max_degree=1, return_list=True)
        >>> [value.shape[-1] for value in by_degree]
        [1, 3]
    """
    require_no_forward_mode("spherical_harmonics", vectors)
    max_degree = require_integer(max_degree, "max_degree")
    require_shape(vectors.ndim > 0 and vectors.shape[-1] == 3, "vectors must have shape (..., 3)")
    if max_degree < 0:
        raise ValueError(f"max_degree must be nonnegative, got {max_degree}")
    if normalization not in _SUPPORTED_NORMALIZATIONS:
        raise ValueError(f"normalization must be one of {sorted(_SUPPORTED_NORMALIZATIONS)}, got {normalization!r}")
    if not vectors.is_floating_point():
        raise TypeError(f"vectors must be floating point, got {vectors.dtype}")
    if vectors.layout is not torch.strided:
        raise unsupported("spherical_harmonics", "requires strided vectors", layout=vectors.layout)

    if (
        vectors.is_cpu or (vectors.is_cuda and functorch_transforms_active())
    ) and vectors.dtype in _SUPPORTED_CPU_DTYPES:
        out = _spherical_harmonics_native(vectors, max_degree, normalize, normalization, eps)
    else:
        out = _spherical_harmonics_cuda(vectors, max_degree, normalize, normalization, eps)
    if return_list:
        return list(_split_degrees(out, max_degree))
    return out


def _spherical_harmonics_cuda(
    vectors: Tensor, max_degree: int, normalize: bool, normalization: str, eps: float
) -> Tensor:
    plan = None
    if is_tracing(vectors):
        supported = _triton_equivariant.supports_spherical_harmonics(vectors, max_degree, normalization=normalization)
    else:
        plan = _triton_equivariant.prepare_spherical_harmonics(vectors, max_degree, normalization=normalization)
        supported = plan is not None
    if not supported:
        raise unsupported(
            "spherical_harmonics",
            "requires a CPU or CUDA float16/bfloat16/float32/float64 (..., 3) tensor",
            dtype=vectors.dtype,
            device=vectors.device,
            shape=tuple(vectors.shape),
        )

    return _triton_equivariant.triton_spherical_harmonics(
        vectors,
        max_degree,
        normalize=normalize,
        normalization=normalization,
        eps=eps,
        plan=plan,
    )


def _split_degrees(output: Tensor, max_degree: int) -> tuple[Tensor, ...]:
    return tuple(output[..., degree * degree : (degree + 1) * (degree + 1)] for degree in range(max_degree + 1))
