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

from oops.runtime import (
    STANDARD_FLOAT_DTYPES,
    functorch_transforms_active,
    is_compiling,
    needs_grad,
    require_integer,
    require_no_forward_mode,
    require_shape,
    resolve_neg_for_layout,
    unsupported,
)

from . import triton as _triton_equivariant
from .native import _se3_basis_native

_SUPPORTED_CPU_DTYPES = (*STANDARD_FLOAT_DTYPES, torch.float64)


def se3_basis(
    relative_positions: Tensor,
    max_degree: int,
    *,
    use_pad_trick: bool = False,
    fully_fused: bool = False,
) -> dict[str, Tensor]:
    r"""Build RFdiffusion-compatible SE(3) basis tensors.

    Args:
        relative_positions: CPU or CUDA float16, bfloat16, float32, or float64
            edge-relative positions shaped ``(..., 3)``. Strided views are accepted.
        max_degree: Nonnegative maximum input and output representation degree.
        use_pad_trick: Add one zero-filled column to pairwise and ``out*_fused``
            bases for RFdiffusion's Tensor-Core packing convention.
        fully_fused: Include the additional packed ``fully_fused`` basis.

    Returns:
        A dictionary of tensors preserving the leading edge dimensions, device,
        and dtype. For each incoming degree ``i`` and outgoing degree ``j``,
        key ``"i,j"`` has trailing shape ``(2*i + 1, 2*min(i, j) + 1, 2*j + 1)``.
        Let ``width = (max_degree + 1)**2`` and ``f(i)`` be the sum of
        ``2*min(i, j) + 1`` over all degrees ``j``. Keys ``out{j}_fused`` have
        trailing shape ``(width, f(j), 2*j + 1)`` and keys ``in{i}_fused`` have
        trailing shape ``(2*i + 1, f(i), width)``. Requested ``fully_fused`` has
        trailing shape ``(width, sum(f(i)), width)``. Padding adds a zero-filled
        column to the last dimension of pairwise and ``out{j}_fused`` tensors.

    Raises:
        ValueError: Relative positions do not have shape ``(..., 3)`` or
            ``max_degree`` is negative.
        TypeError: Relative positions are not floating point.
        OOpsUnsupportedError: Degree, device, dtype, layout, or
            forward-mode differentiation is unsupported.

    Notes:
        Basis construction uses integral-normalized real spherical harmonics and
        the RFdiffusion Clebsch-Gordan convention. Arithmetic uses at least float32
        (and float64 for float64 inputs) before rounding to the input dtype. CUDA
        autocast preserves the input and output dtype. Reverse mode, including
        higher orders, differentiates the clamped normalization
        ``v / max(norm(v), 1e-12)``. Empty edge sets preserve the output keys,
        shapes, and gradient connection. CUDA float16, bfloat16, float32, and
        float64 support ``torch.compile(fullgraph=True, dynamic=True)`` over the
        edge count. CPU inputs use PyTorch operations. Forward-mode differentiation
        is unsupported.

    Examples:
        >>> import torch
        >>> from oops import se3_basis
        >>> positions = torch.tensor([[1.0, 0.0, 0.0]])
        >>> bases = se3_basis(positions, 1, fully_fused=True)
        >>> bases["1,1"].shape
        torch.Size([1, 3, 3, 3])
        >>> bases["fully_fused"].shape
        torch.Size([1, 4, 6, 4])
    """
    require_no_forward_mode("se3_basis", relative_positions)
    max_degree = require_integer(max_degree, "max_degree")
    _check_inputs(relative_positions, max_degree)
    # The representation degree determines the static output keys.
    degree = tuple(range(max_degree + 1))[-1] if is_compiling() else int(max_degree)
    if (
        relative_positions.is_cpu or (relative_positions.is_cuda and functorch_transforms_active())
    ) and relative_positions.dtype in _SUPPORTED_CPU_DTYPES:
        return _se3_basis_native(relative_positions, degree, use_pad_trick=use_pad_trick, fully_fused=fully_fused)
    if not _triton_equivariant.supports_se3_basis(relative_positions):
        raise unsupported(
            "se3_basis",
            "requires a CPU or CUDA float16/bfloat16/float32/float64 (..., 3) tensor",
            max_degree=max_degree,
            dtype=relative_positions.dtype,
            device=relative_positions.device,
            shape=tuple(relative_positions.shape),
        )
    if (
        is_compiling()
        and degree != 0
        and needs_grad(relative_positions)
        and not statically_known_true(relative_positions.numel() == 0)
    ):
        # Saved-layout lowering can drop a negative view's sign.
        relative_positions = resolve_neg_for_layout(relative_positions)
    return _triton_equivariant.triton_se3_basis(
        relative_positions,
        degree,
        use_pad_trick=use_pad_trick,
        fully_fused=fully_fused,
    )


def _check_inputs(relative_positions: Tensor, max_degree: int) -> None:
    require_shape(
        relative_positions.ndim > 0 and relative_positions.shape[-1] == 3, "relative_positions must have shape (..., 3)"
    )
    if not relative_positions.is_floating_point():
        raise TypeError(f"relative_positions must be floating point, got {relative_positions.dtype}")
    if max_degree < 0:
        raise ValueError(f"max_degree must be nonnegative, got {max_degree}")
    if relative_positions.layout is not torch.strided:
        raise unsupported("se3_basis", "requires strided relative_positions", layout=relative_positions.layout)
