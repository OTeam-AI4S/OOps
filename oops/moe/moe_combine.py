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
    require_finite_float,
    require_no_forward_mode,
    require_same_device,
    require_shape,
    require_strided,
    unsupported,
)

from .triton import combine


def moe_combine(
    expert_outputs: Tensor,
    inverse_indices: Tensor,
    weights: Tensor,
    *,
    shared: Tensor | None = None,
    scale: float = 1.0,
) -> Tensor:
    r"""Weight and combine packed expert rows with an optional shared update.

    Args:
        expert_outputs: CUDA float16, bfloat16 or float32 packed rows ``(T*K,C)``.
        inverse_indices: Same-device int64 ``(T,K)`` mapping route slots to
            packed rows, as returned by ``moe_dispatch``. Its contents must
            be a permutation of ``range(T*K)``; values are trusted.
        weights: Same-device float32 route weights ``(T,K)``. They need not be
            normalized and may have either sign.
        shared: Optional same-device float32 initial accumulator ``(T,C)``.
        scale: Finite scalar multiplying routed contributions only.

    Returns:
        Float32 updates ``(T,C)``. For each token, start with shared or zero and
        add ``(expert_outputs[row].float() * weight) * scale`` in original
        route-slot order, from slot 0 through K-1. FP32 arithmetic may use
        fused multiply-add. Shared and all other inputs remain unchanged.

    Raises:
        ValueError: Shapes, metadata/weight dtypes, scale or devices disagree.
        OOpsUnsupportedError: Device, expert dtype, layout, launch limits or forward AD
            are unsupported.

    Notes:
        Supports strided inputs, empty token/channel/route dimensions,
        first-order reverse mode and full-graph compilation. Requested input
        gradients preserve input dtypes. Route-weight gradients use a
        deterministic FP32 channel reduction. Index values are not validated.

    Examples:
        >>> import torch
        >>> from oops import moe_combine
        >>> if torch.cuda.is_available():
        ...     expert_outputs = torch.tensor([[1., 2.], [3., 4.]], device="cuda")
        ...     inverse = torch.tensor([[1], [0]], device="cuda")
        ...     weights = torch.ones(2, 1, device="cuda")
        ...     output = moe_combine(expert_outputs, inverse, weights)
        ...     assert output.tolist() == [[3., 4.], [1., 2.]]
    """
    require_no_forward_mode("moe_combine", expert_outputs, weights, shared)
    if expert_outputs.ndim != 2:
        raise ValueError("expert_outputs must have shape (T*K, C)")
    if inverse_indices.ndim != 2:
        raise ValueError("inverse_indices must have shape (T, K)")
    if inverse_indices.dtype != torch.int64:
        raise ValueError("inverse_indices must have dtype int64")
    tokens, top_k = inverse_indices.shape
    require_shape(expert_outputs.shape[0] == tokens * top_k, "expert_outputs rows must equal T*K")
    if weights.ndim != 2 or weights.dtype != torch.float32:
        raise ValueError("weights must have shape (T, K) and dtype float32")
    require_shape(
        (weights.shape[0] == tokens) & (weights.shape[1] == top_k),
        "weights must have shape (T, K) and dtype float32",
    )
    if expert_outputs.dtype not in STANDARD_FLOAT_DTYPES:
        raise unsupported("moe_combine", "requires float16, bfloat16 or float32 expert outputs")
    if shared is not None:
        if shared.ndim != 2 or shared.dtype != torch.float32:
            raise ValueError("shared must have shape (T, C) and dtype float32")
        require_shape(
            (shared.shape[0] == tokens) & (shared.shape[1] == expert_outputs.shape[1]),
            "shared must have shape (T, C) and dtype float32",
        )
    if isinstance(scale, bool) or not isinstance(scale, (float, int)):
        raise ValueError("scale must be a finite scalar")
    scale = require_finite_float(scale, "scale must be a finite scalar")
    require_same_device("moe_combine", expert_outputs, inverse_indices, weights, shared)
    require_cuda("moe_combine", expert_outputs, inverse_indices, weights, shared)
    require_strided("moe_combine", expert_outputs, inverse_indices, weights, shared)
    return combine(expert_outputs, inverse_indices, weights, shared, scale)
