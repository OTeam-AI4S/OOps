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
    require_cuda,
    require_no_forward_mode,
    require_same_device,
    require_shape,
    require_strided,
    unsupported,
)

from .triton import dispatch


def moe_dispatch(
    input: Tensor,
    expert_indices: Tensor,
    num_experts: int,
    *,
    output_dtype: torch.dtype | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Group independent routed assignments into stable expert-major rows.

    Args:
        input: Strided CUDA float16, bfloat16 or float32 features shaped ``(T, C)``.
        expert_indices: Strided same-device int32/int64 expert IDs shaped ``(T, K)``.
            IDs must lie in ``[0, num_experts)``. Repeated IDs are independent
            assignments. Index values are not validated.
        num_experts: Number of experts, including empty experts. Zero is valid
            when there are no assignments.
        output_dtype: Optional packed dtype among float16, bfloat16 and
            float32. Omitting it preserves the input dtype, including under
            autocast.

    Returns:
        ``(packed, row_offsets, inverse_indices)``. Packed features have shape
        ``(T * K, C)`` in ascending expert-ID order, preserving the original
        token/slot order within an expert. Int64 device offsets have shape
        ``(num_experts + 1,)`` and include the leading zero. Int64 device inverse
        indices have shape ``(T, K)`` and map each original route slot to its
        packed row. These tensors can be passed to grouped linear and combine.

    Raises:
        ValueError: Shapes, index dtype, expert count or devices disagree.
        OOpsUnsupportedError: Device, floating dtype, layout, launch limits or forward AD
            are unsupported.

    Notes:
        Zero token, channel and route dimensions are supported. First-order
        reverse mode and full-graph compilation are supported. Backward sums
        each token's contributions in FP32 in original route-slot order, from
        slot 0 through K-1, then casts the sum to the input dtype.
        Outputs never alias input storage. Index contents are a caller
        precondition; validate untrusted indices before calling this operator.

    Examples:
        >>> import torch
        >>> from oops import moe_dispatch
        >>> if torch.cuda.is_available():
        ...     input = torch.tensor([[1., 2.], [3., 4.]], device="cuda")
        ...     experts = torch.tensor([[1, 0], [1, 1]], device="cuda")
        ...     packed, offsets, inverse = moe_dispatch(input, experts, 2)
        ...     assert packed.shape == (4, 2)
        ...     assert offsets.tolist() == [0, 1, 4]
        ...     assert inverse.tolist() == [[1, 0], [2, 3]]
    """
    require_no_forward_mode("moe_dispatch", input)
    if input.ndim != 2:
        raise ValueError("input must have shape (T, C)")
    if expert_indices.ndim != 2:
        raise ValueError("expert_indices must have shape (T, K) matching input")
    require_shape(expert_indices.shape[0] == input.shape[0], "expert_indices must have shape (T, K) matching input")
    if expert_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("expert_indices must have dtype int32 or int64")
    if isinstance(num_experts, bool) or not isinstance(num_experts, (int, torch.SymInt)):
        raise ValueError("num_experts must be a nonnegative integer")
    require_shape(num_experts >= 0, "num_experts must be a nonnegative integer")
    require_shape(
        (num_experts != 0) | (expert_indices.numel() == 0),
        "moe_dispatch with no experts requires no assignments",
    )
    if input.dtype not in STANDARD_FLOAT_DTYPES:
        raise unsupported("moe_dispatch", "requires float16, bfloat16 or float32 input")
    output_dtype = input.dtype if output_dtype is None else output_dtype
    if output_dtype not in STANDARD_FLOAT_DTYPES:
        raise unsupported("moe_dispatch", "requires float16, bfloat16 or float32 packed dtype")
    require_same_device("moe_dispatch", input, expert_indices)
    require_cuda("moe_dispatch", input, expert_indices)
    require_strided("moe_dispatch", input, expert_indices)
    return dispatch(input, expert_indices, num_experts, output_dtype)
