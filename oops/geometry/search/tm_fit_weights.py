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

from torch import Tensor

from ._contract import _validate_search_inputs
from .triton import triton_tm_fit_weights


def tm_fit_weights(
    predicted: Tensor,
    reference: Tensor,
    paired: Tensor,
    scale: Tensor,
    search_cutoff: Tensor,
) -> tuple[Tensor, Tensor]:
    r"""Select binary fragment-fit weights maximizing cutoff-gated TM terms.

    Args:
        predicted: Dense strided CUDA float64 coordinates with shape
            ``(..., N, 3)``.
        reference: Same-device, same-dtype reference coordinates with shape
            ``(..., N, 3)``.
        paired: Same-device strided bool correspondence mask with shape
            ``(..., N)``.
        scale: Same-device strided positive finite float64 distance scales with
            shape ``(...)``.
        search_cutoff: Same-device strided positive finite float64 scoring
            distance cutoffs with shape ``(...)``.

    Returns:
        Tuple ``(weights, sensitive)`` of contiguous bool CUDA tensors with
        shapes ``(..., N)`` and ``(...)``, respectively.

    Raises:
        TypeError: An operand is not a tensor.
        ValueError: Tensor shapes, ``paired`` dtype, ``scale`` or
            ``search_cutoff`` dtype, or devices are invalid.
        OOpsUnsupportedError: Coordinate dtype, device, layout, or forward-mode differentiation is unsupported.

    Notes:
        Paired coordinates must be finite, and ``scale`` and ``search_cutoff``
        must be positive and finite. Rows with fewer than four paired positions
        return ``False`` weights and ``True`` sensitivity, whereas active rows
        also flag sensitivity when distinct candidate weight masks produce
        overlapping score uncertainty intervals or encounter threshold boundary
        ambiguity. Execution requires NVIDIA CUDA compute capability 8.0 or
        newer; CUDA autocast preserves float64 precision,
        ``requires_grad=True`` inputs are accepted and detached because boolean
        fit masks are non-differentiable, forward-mode AD is unsupported, and
        strided views, logical negative views, empty batches, FakeTensor
        metadata, and ``torch.compile(fullgraph=True, dynamic=True)`` are
        supported.

    Examples:
        >>> import torch
        >>> from oops import tm_fit_weights
        >>> if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        ...     points = torch.tensor(
        ...         [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]],
        ...         dtype=torch.float64,
        ...         device="cuda",
        ...     )
        ...     paired = torch.ones(4, dtype=torch.bool, device="cuda")
        ...     scale = torch.tensor(2.0, dtype=torch.float64, device="cuda")
        ...     weights, sensitive = tm_fit_weights(points, points, paired, scale, scale)
        ...     assert weights.tolist() == [True, True, True, True] and not sensitive.item()
    """
    _validate_search_inputs(
        "tm_fit_weights",
        predicted,
        reference,
        paired,
        scale,
        search_cutoff,
        row_message="tm_fit_weights requires float64 distance scales and scoring cutoffs",
    )
    return triton_tm_fit_weights(
        predicted.detach(),
        reference.detach(),
        paired,
        scale.detach(),
        search_cutoff.detach(),
    )
