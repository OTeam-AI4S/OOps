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

from typing import Literal

from danling.tensors import NestedTensor
from torch import Tensor

from oops.runtime import require_no_forward_mode, require_same_device, require_shape

from .execution import _execute_layout
from .layout import _check_mask_broadcast
from .nested import _triangle_multiplication_nested
from .parameters import (
    TriangleMultiplicationBiases,
    TriangleMultiplicationWeights,
    _check_bias_shapes,
    _check_weight_shapes,
)

_OPERATOR = "triangle_multiplication"


def triangle_multiplication(
    pair: Tensor | NestedTensor,
    pair_mask: Tensor | NestedTensor | None = None,
    *,
    direction: Literal["incoming", "outgoing"] = "outgoing",
    input_norm_weight: Tensor,
    input_norm_bias: Tensor,
    left_value_weight: Tensor,
    left_gate_weight: Tensor,
    right_value_weight: Tensor,
    right_gate_weight: Tensor,
    output_norm_weight: Tensor,
    output_norm_bias: Tensor,
    output_weight: Tensor,
    output_gate_weight: Tensor,
    left_value_bias: Tensor | None = None,
    left_gate_bias: Tensor | None = None,
    right_value_bias: Tensor | None = None,
    right_gate_bias: Tensor | None = None,
    output_bias: Tensor | None = None,
    output_gate_bias: Tensor | None = None,
    input_norm_eps: float = 1e-5,
    output_norm_eps: float = 1e-5,
) -> Tensor | NestedTensor:
    r"""Apply an incoming or outgoing triangle multiplicative update to pair features.

    Pair features have a square token grid; each leading-prefix element is an
    independent execution group. The output gate reads the input-normalized pair.

    Args:
        pair: Dense ``(*prefix, N, N, C)`` pairs or canonical DanLing
            ``NestedTensor`` elements ``(*prefix, N_i, N_i, C)``. Nested packed values may be strided.
        pair_mask: Optional multiplicative mask broadcastable to
            ``(*prefix, N, N)``, or nested elements broadcastable across the pair's static prefix. Floating masks are
            differentiable, including gradients reduced across expanded static
            prefixes. Strided nested masks are supported; ``None`` uses unit weights.
        direction: ``"outgoing"`` or ``"incoming"``, selecting the contraction
            orientation.
        input_norm_weight: input-normalization scale ``(C,)``.
        input_norm_bias: input-normalization bias ``(C,)``.
        left_value_weight: left value matrix ``(H, C)``.
        left_gate_weight: left gate matrix ``(H, C)``.
        right_value_weight: right value matrix ``(H, C)``.
        right_gate_weight: right gate matrix ``(H, C)``.
        output_norm_weight: contraction-normalization scale ``(H,)``.
        output_norm_bias: contraction-normalization bias ``(H,)``.
        output_weight: output projection ``(C, H)``.
        output_gate_weight: output gate projection ``(C, C)``.
        left_value_bias: Optional left value bias ``(H,)``.
        left_gate_bias: Optional left gate bias ``(H,)``.
        right_value_bias: Optional right value bias ``(H,)``.
        right_gate_bias: Optional right gate bias ``(H,)``.
        output_bias: Optional output projection bias ``(C,)``.
        output_gate_bias: Optional output gate bias ``(C,)``.
        input_norm_eps: Epsilon for input normalization.
        output_norm_eps: Epsilon for contraction normalization.

    Returns:
        Pair updates with the input shape, device, and prepared projection dtype.
        Nested results preserve the input topology and logical batch position.
        Empty samples are preserved. No residual addition is applied.

    Raises:
        ValueError: Direction, shapes, devices, representations, or nested
            topologies disagree.
        OOpsUnsupportedError: Device, dtype, layout, channel/launch limits, or
            forward-mode differentiation is unsupported, or captured matmul
            precision no longer matches the execution.

    Notes:
        CUDA float16, bfloat16, and float32 pairs support empty pair and hidden
        channels. All operands share a device. Projection weights and biases match the pair dtype outside
        autocast; normalization affine pairs may use FP32. CUDA FP16/BF16 autocast
        casts pairs and projections to its target dtype while retaining supplied
        normalization affine dtypes. Casts preserve master-parameter gradients.
        Projection biases are added before sigmoid gates.

        First-order reverse mode includes floating masks and all weights/biases;
        forward-mode AD is unsupported. PyTorch's scoped FP32 and relevant
        FP16/BF16 native matmul settings are captured at forward. Changed settings
        before backward or a stale compiled call are rejected. Unsupported calls
        have no reference fallback.

        Dense and packed nested first-order reverse mode support dynamic fullgraph
        compilation. Nested pairs and masks can use either packed token-axis order.
        Masks match token axes per sample and broadcast across static prefixes.
        CUDA Graph capture supports a fixed nested
        topology after representative public-call warmup. Replay may update packed
        values, masks, and weights; changed CPU structural metadata requires a new
        warmup and capture.

    Examples:
        >>> import torch
        >>> from oops import triangle_multiplication
        >>> if torch.cuda.is_available():
        ...     pair = torch.ones(2, 2, 16, device="cuda")
        ...     scale = torch.ones(16, device="cuda")
        ...     bias = torch.zeros(16, device="cuda")
        ...     weight = torch.eye(16, device="cuda")
        ...     parameters = dict(
        ...         input_norm_weight=scale, input_norm_bias=bias,
        ...         left_value_weight=weight, left_gate_weight=weight,
        ...         right_value_weight=weight, right_gate_weight=weight,
        ...         output_norm_weight=scale, output_norm_bias=bias,
        ...         output_weight=weight, output_gate_weight=weight,
        ...     )
        ...     result = triangle_multiplication(pair, direction="outgoing", **parameters)
        ...     assert result.shape == pair.shape
    """
    if direction not in ("incoming", "outgoing"):
        raise ValueError("direction must be 'incoming' or 'outgoing'")
    weights = TriangleMultiplicationWeights(
        input_norm_weight,
        input_norm_bias,
        left_value_weight,
        left_gate_weight,
        right_value_weight,
        right_gate_weight,
        output_norm_weight,
        output_norm_bias,
        output_weight,
        output_gate_weight,
    )
    biases = TriangleMultiplicationBiases(
        left_value_bias,
        left_gate_bias,
        right_value_bias,
        right_gate_bias,
        output_bias,
        output_gate_bias,
    )
    if isinstance(pair, NestedTensor):
        if pair_mask is not None and not isinstance(pair_mask, NestedTensor):
            raise ValueError("triangle_multiplication pair and pair_mask must both use the same NestedTensor layout")
        return _triangle_multiplication_nested(
            pair, pair_mask, direction, weights, biases, input_norm_eps, output_norm_eps
        )
    if isinstance(pair_mask, NestedTensor):
        raise ValueError("triangle_multiplication pair and pair_mask must both use the same NestedTensor layout")
    require_no_forward_mode(_OPERATOR, pair, pair_mask, *weights, *biases)
    _check_shapes(pair, pair_mask, weights)
    _check_bias_shapes(pair.shape[-1], weights.left_value_weight.shape[0], biases)
    require_same_device(_OPERATOR, pair, pair_mask, *weights, *biases)
    return _execute_layout(pair, pair_mask, direction, weights, biases, input_norm_eps, output_norm_eps)


def _check_shapes(pair: Tensor, pair_mask: Tensor | None, weights: TriangleMultiplicationWeights) -> None:
    if pair.dim() < 3:
        raise ValueError(f"pair must have shape (..., N, N, pair_size); got rank {pair.dim()}")
    require_shape(pair.shape[-2] == pair.shape[-3], "pair token dims must be square (N, N)")
    if pair_mask is not None:
        _check_mask_broadcast(pair_mask.shape, pair.shape[:-1], "pair_mask shape must broadcast to pair[..., N, N]")
    _check_weight_shapes(pair.shape[-1], weights)
