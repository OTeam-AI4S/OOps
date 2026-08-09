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

from .dense import _transition_dense
from .nested import _transition_nested


def transition(
    input: Tensor | NestedTensor,
    *,
    input_norm_weight: Tensor,
    input_norm_bias: Tensor,
    gate_weight: Tensor,
    up_weight: Tensor,
    down_weight: Tensor,
    input_norm_eps: float = 1e-5,
) -> Tensor | NestedTensor:
    r"""Apply a normalized SwiGLU transition to the final feature axis.

    The update is a bias-free down projection of the gated/up-projected normalized
    input. No residual addition is applied.

    Args:
        input: Dense strided ``(*prefix, C)`` features or a DanLing
            ``NestedTensor`` whose elements share their final feature width.
        input_norm_weight: Dense strided input-normalization scale ``(C,)``.
        input_norm_bias: Dense strided input-normalization bias ``(C,)``.
        gate_weight: Dense strided gate projection matrix ``(H, C)``.
        up_weight: Dense strided up projection matrix ``(H, C)``.
        down_weight: Dense strided down projection matrix ``(C, H)``.
        input_norm_eps: Epsilon for input normalization.

    Returns:
        Transition updates with the input shape, device, and prepared projection
        dtype. Nested results preserve the input topology.

    Raises:
        ValueError: Operand ranks, shapes, devices, or nested topology are invalid.
        OOpsUnsupportedError: Device, dtype, operand layout or forward-mode
            differentiation is unsupported, or
            captured native matmul precision changes during the execution.

    Notes:
        CUDA float16, bfloat16, and float32 activations are supported. All operands
        share the input device. Projection weights match the activation dtype
        outside autocast; normalization affine parameters may additionally use
        FP32 over half inputs. CUDA FP16/BF16 autocast preserves FP32 inputs through
        normalization and writes the normalized features in the projection dtype.
        Half inputs and projection weights use the autocast target dtype.

        Normalization uses population variance, with FP32 statistics and affine arithmetic.
        The normalized result and both projection results round to the prepared
        projection dtype. SwiGLU is evaluated in FP32 and rounds once after the
        multiply. Affine storage dtype does not change this formula.

        First-order reverse mode is supported; forward-mode AD is unsupported.
        Dynamic fullgraph compilation supports dense activations and packed
        nested layouts. Dense feature and hidden widths may depend on input data.
        PyTorch's scoped FP32 and relevant FP16/BF16 native matmul settings must
        remain unchanged between forward and backward. Stale compiled precision
        state is rejected. Unsupported calls have no reference fallback.

    Examples:
        >>> import torch
        >>> from oops import transition
        >>> if torch.cuda.is_available():
        ...     features = torch.ones(2, 16, device="cuda")
        ...     scale = torch.ones(16, device="cuda")
        ...     bias = torch.zeros(16, device="cuda")
        ...     up = torch.ones(32, 16, device="cuda")
        ...     down = torch.ones(16, 32, device="cuda")
        ...     result = transition(
        ...         features, input_norm_weight=scale, input_norm_bias=bias,
        ...         gate_weight=up, up_weight=up, down_weight=down,
        ...     )
        ...     assert result.shape == features.shape
    """
    weights: tuple[Tensor, ...] = (
        input_norm_weight,
        input_norm_bias,
        gate_weight,
        up_weight,
        down_weight,
    )
    if type(input) is not Tensor and isinstance(input, NestedTensor):
        return _transition_nested(input, weights, input_norm_eps)
    return _transition_dense(input, weights, input_norm_eps)
