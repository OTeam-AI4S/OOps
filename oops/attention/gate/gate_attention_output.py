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
from danling.tensors import NestedTensor
from torch import Tensor

from oops.runtime import require_same_device

from .dense import _gate_attention_output_dense, check_gate_output, dense_projection_jvp
from .forward_ad import (
    compile_gate_jvp,
    compiling_gate_jvp,
    fake_gate_jvp,
    register_gate_jvp,
    unpack_gate_jvp,
)
from .nested import _gate_attention_output_nested


def gate_attention_output(
    attention: Tensor | NestedTensor,
    single: Tensor | NestedTensor,
    *,
    gate_weight: Tensor,
    output_weight: Tensor,
    gate_bias: Tensor | None = None,
    output_bias: Tensor | None = None,
) -> Tensor | NestedTensor:
    r"""Apply a sigmoid gate and output projection to head-major attention values.

    The gate acts on the flattened head/channel axis; the result has one output
    feature vector per query token.

    Args:
        attention: Dense ``(*prefix, H, Q, D)`` values or a
            DanLing ``NestedTensor`` with ``(*prefix_i, H, Q_i, D)`` elements.
            The prefix, query, head, and channel axes may vary across elements.
            The flattened head and channel width ``H * D`` must match the weights.
        single: Gating input ``(*prefix, Q, C)`` or matching nested
            ``(*prefix_i, Q_i, C)`` elements, on the attention device. Each
            element's feature width must match the shared gate weight.
        gate_weight: Matrix ``(H * D, C)`` on that device.
        output_weight: Matrix ``(O, H * D)`` on that device.
        gate_bias: Optional gate projection bias ``(H * D,)``.
        output_bias: Optional output projection bias ``(O,)``.

    Returns:
        Values shaped ``(*prefix, Q, O)`` on the input device, with dtype determined
        by the PyTorch linear/multiply operations and active autocast. A nested
        result preserves the single topology and empty samples with channel width ``O``.

    Raises:
        ValueError: Ranks, shapes, devices, dense/nested representations, or nested
            topologies disagree.
        OOpsUnsupportedError: A nested operand has an unsupported packed layout,
            or a compiled call's captured matmul precision no longer matches
            the active policy.

    Notes:
        The equation is ``linear(sigmoid(linear(single, gate_weight, gate_bias)) *
        attention_flat, output_weight, output_bias)``. CUDA uses fused Triton kernels
        for strided ``float16``, ``bfloat16``, and ``float32`` operands (matching
        outside CUDA autocast) during first-order reverse-mode and forward-mode AD,
        following the effective Triton matmul precision policy.

        CPU, other dtypes (such as ``float64`` and complex), mixed-dtype
        multiplication, and higher-order reverse-mode AD use the native PyTorch
        projection path. Nested operands must share a prefix and query length in
        each element.

        Full-graph compilation supports dense and nested inputs with dynamic
        prefix and query lengths.

    Examples:
        Zero gate logits halve the attention values:

        >>> import torch
        >>> from oops import gate_attention_output
        >>> attention = torch.ones(1, 1, 2)
        >>> single = torch.zeros(1, 3)
        >>> gate_weight = torch.zeros(2, 3)
        >>> output_weight = torch.ones(1, 2)
        >>> gate_attention_output(attention, single, gate_weight=gate_weight, output_weight=output_weight).tolist()
        [[1.0]]
    """
    operands = attention, single, gate_weight, output_weight, gate_bias, output_bias
    if isinstance(attention, NestedTensor):
        if not isinstance(single, NestedTensor):
            raise ValueError("gate_attention_output nested attention requires a NestedTensor single")
        return _gate_attention_output_nested(*operands)
    if isinstance(single, NestedTensor):
        raise ValueError("gate_attention_output dense attention cannot use a NestedTensor single")
    if compiling_gate_jvp(attention):
        check_gate_output(*operands)
        require_same_device("gate_attention_output", *operands)
        return compile_gate_jvp(_dense_gate_jvp, operands, _GATE_JVP_OPERANDS)
    return _gate_attention_output_dense(*operands)


def _native_gate_jvp(attention, single, gate_weight, output_weight, gate_bias, output_bias, amp_dtype):
    with torch.autocast(attention.device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
        return _gate_attention_output_dense(attention, single, gate_weight, output_weight, gate_bias, output_bias)


def _visible_gate_jvp(
    attention,
    single,
    gate_weight,
    output_weight,
    gate_bias,
    output_bias,
    amp_dtype,
    d_attention,
    d_single,
    d_gate,
    d_output,
    d_gate_bias,
    d_output_bias,
    level,
):
    operands, directions = unpack_gate_jvp(
        (attention, single, gate_weight, output_weight, gate_bias, output_bias),
        (d_attention, d_single, d_gate, d_output, d_gate_bias, d_output_bias),
        level,
    )
    with torch.autocast(attention.device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
        return dense_projection_jvp(*operands, *directions)


def _meta_gate_jvp(attention, single, gate_weight, output_weight, gate_bias, output_bias, amp_dtype):
    return fake_gate_jvp(single, output_weight, amp_dtype)


_GATE_JVP_OPERANDS = (0, 1, 2, 3, 4, 5)
_dense_gate_jvp = register_gate_jvp(
    "_dense_gate_jvp",
    "Tensor attention, Tensor single, Tensor gate_weight, Tensor output_weight, Tensor? gate_bias, Tensor? output_bias",
    "ScalarType? amp_dtype",
    _native_gate_jvp,
    _visible_gate_jvp,
    _meta_gate_jvp,
    len(_GATE_JVP_OPERANDS),
    _GATE_JVP_OPERANDS,
)
