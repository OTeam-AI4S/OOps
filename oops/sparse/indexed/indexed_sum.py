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

from ._contract import _indexed_reduction


def indexed_sum(values: Tensor, indices: Tensor, size: int, *, sorted_indices: bool = False) -> Tensor:
    r"""Sum leading-axis value rows into indexed destinations.

    Args:
        values: Dense strided CPU or CUDA float16, bfloat16, float32, or float64
            tensor shaped ``(E, ...)``.
        indices: Same-device int32/int64 destination rows shaped ``(E,)``.
        size: Nonnegative output row count N.
        sorted_indices: Whether destinations are already nondecreasing.

    Returns:
        A tensor shaped ``(N, ...)`` in the value dtype. Each row sums its
        destination's values; rows receiving no values are zero.

    Raises:
        TypeError: Operand, size, or ordering argument types are invalid.
        ValueError: Shapes, index dtypes, output count, or devices disagree.
        RuntimeError: A compiled shape check fails.
        OOpsUnsupportedError: Device, floating dtype, storage layout, or
            forward-mode differentiation is unsupported.

    Notes:
        Destinations must lie in ``[0, N)``. Bounds and declared ordering are
        caller preconditions; device contents are not synchronized for checks.
        CUDA stably groups unsorted destinations. Accumulation uses float64
        for float64 values and float32 otherwise.
        Results cast after complete row sums. Empty axes and strided operands are
        supported. Reverse mode, higher-order reverse mode, FakeTensor, and
        full-graph compilation are supported. Results repeat on one GPU, with
        possible last-bit differences across devices. Resolve external negative
        views before entering a Torch 2.13 Inductor compiled caller.

    Examples:
        >>> import torch
        >>> from oops import indexed_sum
        >>> values = torch.tensor([4., 5., 6.])
        >>> index = torch.tensor([2, 0, 2])
        >>> assert indexed_sum(values, index, 3).tolist() == [5., 0., 10.]
    """
    return _indexed_reduction("indexed_sum", values, indices, size, sorted_indices)
