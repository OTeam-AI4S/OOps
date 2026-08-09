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

from .execution import PairProjectionLayout, _project_pairs
from .nested import _norm_projection_nested


def norm_projection(
    pair: Tensor | NestedTensor,
    *,
    pair_norm_weight: Tensor,
    pair_norm_bias: Tensor | None,
    projection_weight: Tensor,
    pair_norm_eps: float = 1e-5,
    output_layout: PairProjectionLayout = "head_last",
) -> Tensor | NestedTensor:
    r"""Normalize pair features and project their channels to attention heads.

    Rectangular pairs are supported. ``output_layout`` selects a channel-last or
    head-major result.

    Args:
        pair: Dense ``(*prefix, Q, K, C)`` pair features or DanLing ``NestedTensor``
            elements ``(*prefix_i, Q_i, K_i, C)``. Element axes before the
            shared channel width may be ragged. Dense and packed values may be strided.
        pair_norm_weight: Normalization scale ``(C,)`` on the pair device, in FP32 or
            the pair dtype.
        pair_norm_bias: Optional normalization bias ``(C,)`` on the pair device, in
            FP32 or the pair dtype.
        projection_weight: Bias-free projection matrix ``(H, C)`` on
            the pair device, matching the pair dtype outside autocast.
        pair_norm_eps: Epsilon added to the pair normalization variance.
        output_layout: ``"head_last"`` for ``(*prefix, Q, K, H)`` or
            ``"head_major"`` for ``(*prefix, H, Q, K)``.

    Returns:
        Projected pairs on the input device in the prepared projection dtype.
        Dense results are contiguous in the selected layout. Nested elements have
        ``(*prefix_i, Q_i, K_i, H)`` or ``(*prefix_i, H, Q_i, K_i)`` shape. Results preserve the
        packed pair-axis order and logical batch position.

    Raises:
        ValueError: Shapes, devices, output layout, or nested topology are invalid.
        OOpsUnsupportedError: Device, dtype, layout, channel/launch
            limits, or forward-mode differentiation is unsupported, or the nested
            wrapper is rankless and empty.

    Notes:
        Nonempty calls serve CUDA float16, bfloat16, or float32 pairs with positive
        channel widths that fit the device's projection tiles. Affine arithmetic and centered
        variance use FP32, then the normalized result rounds once to the projection
        dtype. CUDA FP16/BF16 autocast preserves the original input dtype through
        normalization and selects the projection/output dtype; master-weight casts
        remain autograd edges. FP32 projection follows scoped matmul precision;
        IEEE precision does not promise bitwise agreement with PyTorch composition.

        First-order reverse mode is supported; forward-mode AD is rejected even
        for empty output. Empty dense inputs and zero-sized nested elements preserve
        output shapes and zero-gradient connections. Forward and first-order reverse
        mode support ``torch.compile(fullgraph=True, dynamic=True)`` for dense and packed nested inputs.
        Unsupported calls have no reference fallback.

    Examples:
        >>> import torch
        >>> from oops import norm_projection
        >>> if torch.cuda.is_available():
        ...     pair = torch.ones(1, 2, 3, 16, device="cuda")
        ...     scale = torch.ones(16, device="cuda")
        ...     weight = torch.ones(2, 16, device="cuda")
        ...     result = norm_projection(
        ...         pair, pair_norm_weight=scale, pair_norm_bias=None,
        ...         projection_weight=weight, output_layout="head_major",
        ...     )
        ...     assert result.shape == (1, 2, 2, 3)
    """
    if isinstance(pair, NestedTensor):
        return _norm_projection_nested(
            pair,
            pair_norm_weight,
            pair_norm_bias,
            projection_weight,
            pair_norm_eps,
            output_layout=output_layout,
        )

    return _project_pairs(
        pair, pair_norm_weight, pair_norm_bias, projection_weight, pair_norm_eps, output_layout=output_layout
    )
