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

from danling.tensors import NestedTensor
from torch import Tensor

from oops.runtime import require_nonnegative_real

from .dense import _masked_knn_dense
from .nested import _masked_knn_nested


def masked_knn(
    coordinates: Tensor | NestedTensor,
    mask: Tensor | NestedTensor,
    num_neighbors: int,
    *,
    eps: float = 1e-6,
) -> tuple[Tensor | NestedTensor, Tensor | NestedTensor, Tensor | NestedTensor]:
    r"""Find fixed-width masked nearest neighbors within each sample.

    Args:
        coordinates: Dense ``(N, 3)`` or ``(B, N, 3)`` Tensor, or NestedTensor
            with ``(N_i, 3)`` elements, of CUDA float16, bfloat16, or float32
            coordinates. Packed NestedTensor values may be non-contiguous views.
        mask: Matching dense ``(N,)`` or ``(B, N)`` Tensor, or NestedTensor with
            ``(N_i,)`` elements. Nonzero values are true. Supported CUDA dtypes
            are bool, signed and unsigned 8/16/32/64-bit integers, float16,
            bfloat16, float32, and float64.
        num_neighbors: Non-negative integer number of output slots.
        eps: Finite non-negative real scalar added to squared distances
            before square root.

    Returns:
        A tuple of distance, sample-local index, and validity tensors matching
        the dense or NestedTensor container of ``coordinates``, with trailing
        shape ``(..., N, num_neighbors)`` or ``(N_i, num_neighbors)`` elements.
        Distances retain the coordinate dtype, indices are int64, and validity
        is bool. Samples stay independent and NestedTensor topology is preserved.

    Raises:
        TypeError: ``coordinates`` and ``mask`` are not both Tensors or both
            NestedTensors, ``num_neighbors`` is not an int, or ``eps`` is not a
            non-boolean real number.
        ValueError: Shapes, counts, scalar range, sample alignment, devices, or
            logical topology violate the contract.
        OOpsUnsupportedError: Device, dtype, layout, launch extent,
            or forward-mode differentiation is unsupported.

    Notes:
        Each true query considers all true targets in its own sample, including
        itself. Neighbors sort by float32 squared distance, then local index;
        squared distances are capped at the largest finite float32 value, and
        distances are ``sqrt(distance_sq + eps)`` in float32, with zero VJP at
        coincident endpoints when ``eps=0``. Missing slots have index zero,
        false validity, and the row's largest valid distance plus one (or one
        for rows with no valid targets); fillers carry no coordinate gradient,
        and storage casts follow normal overflow behavior. Empty samples are
        supported. Reverse mode differentiates valid selected distances at both
        endpoints while excluding selection, indices, validity, and fillers:
        coordinate gradients accumulate float32 edge contributions via atomic
        adds by default, or via sorted-target deterministic float32 accumulation
        when ``torch.are_deterministic_algorithms_enabled()`` is true, before
        casting to the coordinate dtype. Higher-order reverse-mode
        differentiation differentiates the selected distances at fixed neighbor
        selection. Full-graph compilation is supported, and forward-mode AD is
        unsupported.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> from oops import masked_knn
        >>> if torch.cuda.is_available():
        ...     values = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], device="cuda")
        ...     points = NestedTensor([values], ragged_dims=(0,))
        ...     mask = NestedTensor([torch.ones(2, dtype=torch.bool, device="cuda")], ragged_dims=(0,))
        ...     distances, indices, valid = masked_knn(points, mask, 2, eps=0)
        ...     assert distances.values().shape == (2, 2)
        ...     assert indices.values()[0].tolist() == [0, 1]
        ...     assert valid.values().all().item()
    """
    is_nested_coords = isinstance(coordinates, NestedTensor)
    is_nested_mask = isinstance(mask, NestedTensor)
    if type(num_neighbors) is not int:
        raise TypeError("num_neighbors must be an int")
    if num_neighbors < 0:
        raise ValueError("num_neighbors must be non-negative")
    if isinstance(eps, bool) or not isinstance(eps, Real):
        raise TypeError("eps must be a real number")
    eps = require_nonnegative_real(eps, "eps must be a finite non-negative float")

    if not is_nested_coords and not is_nested_mask:
        if not isinstance(coordinates, Tensor) or not isinstance(mask, Tensor):
            raise TypeError("masked_knn coordinates and mask must both be NestedTensor or both be Tensor")
        return _masked_knn_dense(coordinates, mask, num_neighbors, eps)
    if not is_nested_coords or not is_nested_mask:
        raise TypeError("masked_knn coordinates and mask must both be NestedTensor or both be Tensor")
    return _masked_knn_nested(coordinates, mask, num_neighbors, eps)
