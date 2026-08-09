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

from .dense import _triangle_attention_dense
from .nested import _triangle_attention_nested


def triangle_attention(
    query: Tensor | NestedTensor,
    key: Tensor | NestedTensor,
    value: Tensor | NestedTensor,
    *,
    mask: Tensor | NestedTensor | None = None,
    triangle_bias: Tensor | NestedTensor | None = None,
    scale: float | None = None,
) -> Tensor | NestedTensor:
    r"""Apply row-wise triangle attention over the column axis of pair features.

    Each row has an independent softmax domain. Dense row and column lengths may
    differ.

    Args:
        query: Dense ``(*prefix, R, C, H, D)`` queries, with any number of prefix
            axes, or a DanLing ``NestedTensor`` containing square
            ``(*prefix, N_i, N_i, H, D)`` elements.
        key: Keys matching the query shape, dtype, device, and nested topology.
        value: Values matching the query shape, dtype, device, and nested topology.
        mask: Optional bool keep-mask broadcastable to ``(*prefix, R, C)`` or a
            nested mask whose static prefix broadcasts to the query prefix. ``False``
            excludes a key column; ``None`` keeps every key.
        triangle_bias: Optional additive bias ``(*prefix, R|1, H, C, C)`` or nested
            ``(*prefix, N_i|1, H, N_i, N_i)`` elements with a broadcastable static prefix.
            Its dtype may match Q/K/V or be FP32, including outside autocast.
        scale: Python scalar multiplying Q.K before bias addition. ``None`` uses
            ``D ** -0.5``.

    Returns:
        Attention values with the query shape, dtype, and device. A nested result
        preserves the query topology, logical batch position, and packed pair-axis order. Fully
        masked rows return zero. Empty domains preserve the output shape and
        contribute zero gradients.

    Raises:
        ValueError: Shapes, devices, dense/nested representations, or nested
            topologies disagree.
        OOpsUnsupportedError: The device, dtype, layout,
            launch limits, or requested forward-mode differentiation is unsupported.

    Notes:
        Q/K/V share one CUDA device and float16, bfloat16, or float32 dtype.
        Dense strided inputs and empty nested samples are accepted.
        Mask and bias share the Q/K/V device. Nested inputs may use wholly
        rectangular storage. Ragged Q/K/V share a pair-axis order; mask and bias
        may choose theirs independently. Packed static axes may be permuted.
        Samples retain separate softmax domains.

        First-order reverse mode differentiates Q/K/V and bias. Bias gradients sum
        shared-row and broadcast-prefix contributions to the original shape and dtype.
        Fully masked rows contribute zero to all input gradients. On SM89,
        first-order reverse mode supports PyTorch deterministic-algorithm mode.
        FP32 contractions
        capture the effective scoped PyTorch matmul precision at forward and reuse
        it in backward even if the setting changes. Bool masks are not
        differentiable; forward-mode AD is unsupported. There is no reference
        fallback for unsupported calls.

        Supported layouts work with ``torch.compile(fullgraph=True)``. Batch, row,
        and column lengths may vary; head size is static within a compiled graph.

    Examples:
        >>> import torch
        >>> from oops import triangle_attention
        >>> if torch.cuda.is_available():
        ...     q = torch.ones(2, 3, 1, 16, device="cuda")
        ...     result = triangle_attention(q, q, q)
        ...     assert result.shape == q.shape
    """
    if isinstance(query, NestedTensor):
        if not isinstance(key, NestedTensor) or not isinstance(value, NestedTensor):
            raise ValueError("triangle_attention query, key, and value must all use the same NestedTensor layout")
        if mask is not None and not isinstance(mask, NestedTensor):
            raise ValueError("triangle_attention mask must use the same NestedTensor layout as nested query/key/value")
        if triangle_bias is not None and not isinstance(triangle_bias, NestedTensor):
            raise ValueError(
                "triangle_attention triangle_bias must use a compatible NestedTensor layout with nested query/key/value"
            )
        return _triangle_attention_nested(query, key, value, mask, triangle_bias, scale)
    if isinstance(key, NestedTensor) or isinstance(value, NestedTensor):
        raise ValueError("triangle_attention query, key, and value must all use the same NestedTensor layout")
    if isinstance(mask, NestedTensor) or isinstance(triangle_bias, NestedTensor):
        raise ValueError("triangle_attention dense query/key/value cannot use NestedTensor mask or triangle_bias")
    return _triangle_attention_dense(query, key, value, mask, triangle_bias, scale)
