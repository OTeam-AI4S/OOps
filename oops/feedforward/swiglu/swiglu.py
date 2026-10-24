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

from danling.tensors import NestedTensor
from torch import Tensor

from ._contract import _validate_operands
from .nested import _pack_swiglu_input, _unpack_swiglu_output
from .triton import run_swiglu


def swiglu(
    input: Tensor | NestedTensor,
    *,
    gate_weight: Tensor,
    up_weight: Tensor,
    down_weight: Tensor,
) -> Tensor | NestedTensor:
    r"""Apply a bias-free SwiGLU FFN without normalization or a residual.

    Args:
        input: CUDA features shaped ``(*prefix, C)`` with a final static channel,
            or a DanLing NestedTensor with a static final element channel.
        gate_weight: Gate projection ``(H, C)``.
        up_weight: Value projection ``(H, C)``.
        down_weight: Output projection ``(C, H)``.

    Returns:
        ``linear(silu(linear(input, gate_weight)) * linear(input, up_weight),
        down_weight)`` with the input shape and prepared projection dtype.
        Nested inputs retain their topology.

    Raises:
        ValueError: Shapes, devices, or nested topology disagree.
        OOpsUnsupportedError: Device, dtype, AD mode, or a captured matmul
            precision state is unsupported.

    Notes:
        FP16/BF16/FP32 and empty dimensions are supported. CUDA half
        autocast selects the projection dtype and preserves master gradients.
        Projections round to that dtype; the SiLU product uses FP32 and rounds
        once before the down projection. Native GEMMs follow PyTorch's scoped
        matmul controls, which must stay unchanged through backward.

        First-order reverse mode and full-graph compilation are supported.
        Forward mode and higher-order AD are unsupported. Weight gradients
        accumulate in FP32 before casting to the prepared parameter dtype.
        Unsupported inputs have no reference fallback.

    Examples:
        >>> import torch
        >>> from oops import swiglu
        >>> if torch.cuda.is_available():
        ...     input = torch.zeros(2, 4, device="cuda")
        ...     gate_weight = torch.ones(3, 4, device="cuda")
        ...     up_weight = torch.ones_like(gate_weight)
        ...     down_weight = torch.ones(4, 3, device="cuda")
        ...     output = swiglu(input, gate_weight=gate_weight, up_weight=up_weight, down_weight=down_weight)
        ...     assert torch.equal(output, input)
    """
    weights = gate_weight, up_weight, down_weight
    nested = input if isinstance(input, NestedTensor) else None
    if nested is not None:
        input, channel_axis = _pack_swiglu_input(nested, weights)
    if input.ndim < 1:
        raise ValueError("swiglu input must have a final channel axis")
    dtype = _validate_operands("swiglu", input, weights, grouped=False)
    output = run_swiglu(input, *weights, dtype=dtype)
    if nested is not None:
        return _unpack_swiglu_output(nested, output, channel_axis)
    return output
