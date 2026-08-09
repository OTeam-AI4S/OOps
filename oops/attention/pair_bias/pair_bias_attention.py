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

from oops.runtime import require_no_forward_mode

from .execution import _execute_pair_bias_attention


def pair_bias_attention(
    query: Tensor | NestedTensor,
    key: Tensor | NestedTensor,
    value: Tensor | NestedTensor,
    *,
    mask: Tensor | NestedTensor | None = None,
    pair_bias: Tensor | NestedTensor | None = None,
    scale: float | None = None,
) -> Tensor | NestedTensor:
    r"""Apply scaled dot-product attention with an optional additive pair bias.

    Q/K/V use head-major layouts. Each prefix element and group has an independent
    softmax domain; query and key lengths may differ.

    Args:
        query: Dense ``(*prefix, S, H, Q, D)`` queries or a DanLing ``NestedTensor``
            with ``(S, H, Q_i, D)`` or ``(S_i, H, Q, D)`` elements, or doubly
            ragged ``(S_i, H, Q_i, D)`` elements with either group/token packed-axis order. Rank 3
            omits prefix and group; rank 4 omits the prefix. Nested operands may
            prepend static group axes or consistently omit ``S`` to use one group.
        key: Keys with the query prefix, groups, heads, channels, and dtype,
            replacing ``Q`` with ``K``. A nested token axis can be uniform without
            declaring it ragged, independently for query, key, and value.
        value: Values matching the key shape, dtype, device, and nested topology.
        mask: Optional bool keep-mask ``(*prefix, S|1, K)``,
            ``(*prefix, S|1, Q|1, K)``, or ``(*prefix, S|1, H|1, Q|1, K)``.
            Omit prefix/group axes consistently with Q/K/V. ``False`` excludes a
            key or pair; ``None`` keeps all pairs. A nested mask has matching
            ``(S|1, K_i)``, ``(S|1, Q_i|1, K_i)``, or
            ``(S|1, H|1, Q_i|1, K_i)`` elements. With implicit groups, a
            ``(Q, K_i)`` mask selects pairs even when Q equals H. The shorthand
            ``(H, K_i)`` selects heads only when its rows cannot represent queries.
            Use ``(H, 1, K_i)`` for an unambiguous per-head key mask. For ragged groups, a
            per-group key mask has ``(S_i, H|1, K_i)`` elements, and a per-group
            pair mask has ``(S_i, H|1, Q_i, K_i)`` elements.
        pair_bias: Optional additive bias ``(*prefix, S|1, H|1, Q|1, K|1)``.
            A rank-5 bias may share a single batch entry. Nested elements have
            shape ``(*prefix, S_i|1, H|1, Q_i|1, K_i|1)``. Omitting the group
            axis shares the bias across groups, preserving the full prefix.
            If the prefix and group sizes coincide, specify a singleton prefix
            explicitly to vary the bias by group instead.
            Bias uses either the Q/K/V dtype or float32.
        scale: Python scalar multiplying Q.K before bias addition. ``None`` uses
            ``D ** -0.5``.

    Returns:
        Attention values with the query shape, dtype, and device. A nested result
        preserves the query topology. Fully masked query rows and rows with no keys return zero.

    Raises:
        ValueError: Shapes, devices, dense/nested representations, or nested
            topologies disagree.
        OOpsUnsupportedError: The device, dtype, layout, launch limits, or requested
            forward-mode differentiation is unsupported.

    Notes:
        Full-graph compilation supports dense inputs with dynamic query and key
        lengths and the supported rectangular and token-major nested layouts.

        Q/K/V share one CUDA device and float16, bfloat16, or float32 dtype. Dense
        and nested packed operands may be strided. Dense mask batch-prefix axes
        may match the corresponding Q/K/V axis or use a singleton extent.
        Nested Q/K/V may have a different group count per sample, with static or
        ragged token lengths. Each operand may pack its ragged group and token axes
        in either order.
        Masks may broadcast groups, heads, or queries per element.
        Nested bias broadcasting is per element.
        Masks and bias share the Q/K/V device.

        First-order reverse mode differentiates Q/K/V and bias. Broadcast bias
        gradients are summed to the original shape and returned in its dtype.
        FP32 contractions capture the effective scoped PyTorch matmul precision at
        forward and reuse it in backward even if the setting changes. The bool
        mask is not differentiable; forward-mode AD is unsupported. Unsupported
        calls raise instead of selecting a reference fallback.

    Examples:
        >>> import torch
        >>> from oops import pair_bias_attention
        >>> if torch.cuda.is_available():
        ...     q = torch.ones(1, 2, 16, device="cuda")
        ...     result = pair_bias_attention(q, q, q)
        ...     assert result.shape == q.shape
    """
    return _execute_pair_bias_attention(query, key, value, mask, pair_bias, scale, validate_primals=_check_forward_mode)


def _check_forward_mode(query: Tensor, key: Tensor, value: Tensor, pair_bias: Tensor | None) -> None:
    require_no_forward_mode("pair_bias_attention", query, key, value, pair_bias)
