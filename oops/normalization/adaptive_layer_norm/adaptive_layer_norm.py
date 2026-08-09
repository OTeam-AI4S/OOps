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

from .dense import _adaptive_layer_norm_dense
from .nested import _adaptive_layer_norm_nested


def adaptive_layer_norm(
    input: Tensor | NestedTensor,
    conditioning: Tensor | NestedTensor,
    conditioning_projection_weight: Tensor,
    conditioning_scale_bias: Tensor,
    conditioning_norm_weight: Tensor | None = None,
    *,
    input_norm_eps: float = 1e-5,
    conditioning_norm_eps: float = 1e-5,
) -> Tensor | NestedTensor:
    r"""Apply conditioning-dependent scale and shift to normalized CUDA activations.

    The packed projection yields ``scale`` and ``shift``; the result is
    ``sigmoid(scale + conditioning_scale_bias) * LN(input) + shift``.

    Args:
        input: CUDA float16, bfloat16, or float32 activations ``(..., C)``, or
            nested activations with a uniform final feature width. Packed values may be strided.
        conditioning: Features ``(..., K)`` matching the activation's leading dimensions.
            For rank-three-or-higher dense inputs ``(..., S, Q, C)``, the conditioning
            sample axis may be ``1`` instead of ``S``; other leading axes match exactly.
            With ``K=0``, the conditioning projection contributes zero to scale and shift.
        conditioning_projection_weight: Matrix ``(2 * C, K)``. The first ``C`` rows
            project scale and the remaining rows project the bias-free shift.
        conditioning_scale_bias: Scale-projection bias ``(C,)``.
        conditioning_norm_weight: Optional conditioning normalization scale ``(K,)``;
            conditioning normalization has no affine bias.
        input_norm_eps: Variance stabilizer for activation normalization.
        conditioning_norm_eps: Variance stabilizer for conditioning normalization.

    Returns:
        Values with the activation shape and nested topology, in the prepared compute dtype.
        Outside autocast this is the shared operand dtype; CUDA half autocast selects its target dtype.
        Empty activation domains preserve shape and have zero gradients.

    Raises:
        ValueError: Projection or normalization parameter shapes, devices, or
            nested representations/topologies disagree.
        OOpsUnsupportedError: CUDA, dtype, activation/conditioning shape, layout,
            or tensor-extent requirements are not met, a forward-mode tangent is supplied, or relevant matmul precision
            settings change between forward and backward.

    Notes:
        Operands share a device and, outside CUDA half autocast, one dtype. Autocast casts
        activations and parameters through differentiable edges, retaining float32
        master-parameter gradients. Normalization and shared gradient reductions use float32.
        First-order and higher-order reverse mode support every floating operand. Broadcast
        conditioning gradients sum over the sample axis; forward-mode AD is unsupported.
        Nested operands match logical token axes within each element. They may use different packed
        orders or batch axis positions. The conditioning sample axis may be singleton per element.
        Forward and first-order reverse mode support
        ``torch.compile(fullgraph=True, dynamic=True)`` for dense and packed nested
        inputs with fixed feature widths.
        The ``AdaptiveLayerNorm`` module follows PyTorch broadcasting and dtype rules.

    Examples:
        >>> import torch
        >>> from oops import adaptive_layer_norm
        >>> if torch.cuda.is_available():
        ...     x = torch.zeros(2, 16, device="cuda")
        ...     conditioning = torch.zeros_like(x)
        ...     weight = torch.zeros(32, 16, device="cuda")
        ...     bias = torch.zeros(16, device="cuda")
        ...     y = adaptive_layer_norm(x, conditioning, weight, bias)
        ...     assert y.shape == x.shape and y.dtype == x.dtype
    """
    dense_exact = type(input) is Tensor and type(conditioning) is Tensor
    if not dense_exact:
        if isinstance(input, NestedTensor):
            if not isinstance(conditioning, NestedTensor):
                raise ValueError(
                    "adaptive_layer_norm input and conditioning must both be NestedTensor or both be dense"
                )
            return _adaptive_layer_norm_nested(
                input,
                conditioning,
                conditioning_projection_weight,
                conditioning_scale_bias,
                conditioning_norm_weight,
                input_norm_eps,
                conditioning_norm_eps,
            )
        if isinstance(conditioning, NestedTensor):
            raise ValueError("adaptive_layer_norm input and conditioning must both be NestedTensor or both be dense")

    return _adaptive_layer_norm_dense(
        input,
        conditioning,
        conditioning_projection_weight,
        conditioning_scale_bias,
        conditioning_norm_weight,
        input_norm_eps,
        conditioning_norm_eps,
    )
