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
from .triton import triton_gdt_paths


def gdt_paths(
    predicted: Tensor,
    reference: Tensor,
    paired: Tensor,
    seeds: int = 32,
    *,
    width: int = 7,
    iterations: int = 16,
) -> tuple[Tensor, Tensor]:
    r"""Refine contiguous fragment superpositions across the four GDT distance thresholds.

    Args:
        predicted: Dense strided CUDA float64 coordinates with shape
            ``(..., N, 3)``.
        reference: Same-device, same-dtype reference coordinates with shape
            ``(..., N, 3)``.
        paired: Same-device strided bool correspondence mask with shape
            ``(..., N)``.
        seeds: Positive integer count of starting fragments per threshold.
        width: Integer count of adjacent paired positions per initial fragment,
            at least three.
        iterations: Positive integer maximum number of superposition steps per
            path, including the initial fragment fit.

    Returns:
        Tuple ``(counts, sensitive)`` of contiguous CUDA tensors with shape
        ``(..., 4, seeds)`` in int64 and bool, respectively, ordered across GDT
        cutoffs 1, 2, 4, and 8 in coordinate units. Inliers lie strictly within
        each cutoff.

    Raises:
        TypeError: An operand is not a tensor, or ``seeds``, ``width``, or
            ``iterations`` is not an ``int``.
        ValueError: Tensor shapes, ``paired`` dtype, devices, or integer search
            bounds are invalid.
        OOpsUnsupportedError: Coordinate dtype, device, layout, or forward-mode differentiation is unsupported.

    Notes:
        Unpaired coordinates are masked out before counting available pairs and
        measuring coordinate extent. Rows with fewer than ``width`` paired
        positions return zero counts and ``False`` sensitivity, whereas rows
        with at least ``width`` paired positions whose masked maximum absolute
        coordinate exceeds ``100_000`` or is nonfinite return zero counts and
        ``True`` sensitivity. On active paths, sensitivity marks trajectories
        where rotational conditioning or cutoff boundary proximity could alter
        discrete inlier counts. Execution requires NVIDIA CUDA compute
        capability 8.0 or newer; CUDA autocast preserves float64 precision,
        ``requires_grad=True`` coordinates are accepted and detached because
        outputs are non-differentiable, forward-mode AD is unsupported, and
        strided views, logical negative views, empty batches, FakeTensor
        metadata, and ``torch.compile(fullgraph=True, dynamic=True)`` are
        supported.

    Examples:
        >>> import torch
        >>> from oops import gdt_paths
        >>> if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        ...     points = torch.tensor(
        ...         [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]],
        ...         dtype=torch.float64,
        ...         device="cuda",
        ...     )
        ...     paired = torch.ones(4, dtype=torch.bool, device="cuda")
        ...     counts, sensitive = gdt_paths(points, points, paired, 2, width=3, iterations=4)
        ...     assert counts.tolist() == [[4, 4], [4, 4], [4, 4], [4, 4]] and not sensitive.any()
    """
    if type(seeds) is not int:
        raise TypeError("gdt_paths seeds must be an int")
    if type(width) is not int:
        raise TypeError("gdt_paths width must be an int")
    if type(iterations) is not int:
        raise TypeError("gdt_paths iterations must be an int")
    if seeds <= 0:
        raise ValueError("gdt_paths requires a positive seed count")
    if width < 3:
        raise ValueError("gdt_paths requires a width of at least three")
    if iterations <= 0:
        raise ValueError("gdt_paths requires a positive iteration count")
    _validate_search_inputs("gdt_paths", predicted, reference, paired)
    return triton_gdt_paths(predicted.detach(), reference.detach(), paired, seeds, width, iterations)
