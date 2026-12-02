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
from .triton import triton_tm_search


def tm_search(
    predicted: Tensor,
    reference: Tensor,
    paired: Tensor,
    scale: Tensor,
) -> tuple[Tensor, Tensor]:
    r"""Search fragment superpositions for the maximum unnormalized TM-score sum.

    Args:
        predicted: Dense strided CUDA float64 coordinates with shape
            ``(..., N, 3)``.
        reference: Same-device, same-dtype reference coordinates with shape
            ``(..., N, 3)``.
        paired: Same-device strided bool correspondence mask with shape
            ``(..., N)``.
        scale: Same-device strided positive finite float64 distance scales with
            shape ``(...)``.

    Returns:
        Tuple ``(score, sensitive)`` of contiguous CUDA tensors with batch
        shape ``(...)`` in float64 and bool, respectively.

    Raises:
        TypeError: An operand is not a tensor.
        ValueError: Tensor shapes, ``paired`` dtype, ``scale`` dtype, or
            devices are invalid.
        OOpsUnsupportedError: Coordinate dtype, device, layout, or forward-mode differentiation is unsupported.

    Notes:
        Paired coordinates must be finite and ``scale`` must be positive and
        finite. Rows with fewer than four paired positions return a provisional
        score of ``-1.0`` and ``True`` sensitivity, whereas rows with at least
        four paired positions sweep full and multi-scale fragment windows and
        flag sensitivity whenever rotational conditioning or refinement cutoff
        proximity makes a trajectory numerically ambiguous.

        Execution requires NVIDIA CUDA compute capability 8.0 or newer.
        CUDA autocast preserves float64 precision. The search accepts and
        detaches inputs with ``requires_grad=True`` because fragment selection
        is discrete. Forward-mode AD is unsupported. Strided views, logical
        negative views, empty batches, FakeTensor metadata, and
        ``torch.compile(fullgraph=True, dynamic=True)`` are supported.

    Examples:
        >>> import torch
        >>> from oops import tm_search
        >>> if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        ...     points = torch.tensor(
        ...         [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]],
        ...         dtype=torch.float64,
        ...         device="cuda",
        ...     )
        ...     paired = torch.ones(4, dtype=torch.bool, device="cuda")
        ...     scale = torch.tensor(2.0, dtype=torch.float64, device="cuda")
        ...     score, sensitive = tm_search(points, points, paired, scale)
        ...     assert score.item() == 4.0 and not sensitive.item()
    """
    _validate_search_inputs(
        "tm_search",
        predicted,
        reference,
        paired,
        scale,
        row_message="tm_search requires float64 distance scales",
    )
    return triton_tm_search(predicted.detach(), reference.detach(), paired, scale.detach())
