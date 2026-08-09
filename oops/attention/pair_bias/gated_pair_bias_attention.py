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
from torch._C import _functorch
from torch.autograd import forward_ad

from oops.runtime import (
    functorch_transforms_active,
    has_forward_mode_tangent,
    is_compiling,
    native_autograd,
    require_no_forward_mode,
    require_same_device,
    unsupported,
)

from ..gate.dense import check_gate_output, dense_projection_jvp
from ..gate.forward_ad import compile_gate_jvp, compiling_gate_jvp, fake_gate_jvp, register_gate_jvp, unpack_gate_jvp
from .execution import _execute_pair_bias_attention
from .gated import _execute_gated_pair_bias_attention
from .primal import _primal_attention


def gated_pair_bias_attention(
    single: Tensor | NestedTensor,
    query: Tensor | NestedTensor,
    key: Tensor | NestedTensor,
    value: Tensor | NestedTensor,
    *,
    mask: Tensor | NestedTensor | None = None,
    pair_bias: Tensor | NestedTensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    gate_bias: Tensor | None = None,
    output_bias: Tensor | None = None,
    scale: float | None = None,
) -> Tensor | NestedTensor:
    r"""Apply pair-bias attention, sigmoid gating, and an output projection.

    This composes ``pair_bias_attention`` with ``gate_attention_output``
    and returns one projected feature vector per query token.

    Args:
        single: Dense ``(*prefix, Q, C)`` gating input or matching nested
            ``(Q_i, C)`` or ``(S, Q_i, C)`` elements.
        query: Head-major ``(*prefix, H, Q, D)`` or nested queries accepted by
            pair-bias attention.
        key: Keys matching the query prefix, heads, and channels, with key length
            ``K`` in place of ``Q``.
        value: Values matching the key shape, dtype, device, and nested topology.
        mask: Optional bool key or pair keep-mask accepted by pair-bias attention.
            ``None`` keeps all keys; an all-true mask is equivalent.
        pair_bias: Required additive bias accepted by pair-bias attention.
        gate_weight: Required matrix ``(H * D, C)``.
        output_weight: Required matrix ``(O, H * D)``.
        gate_bias: Optional bias ``(H * D,)`` added before the gate sigmoid.
        output_bias: Optional bias ``(O,)`` added by the output projection.
        scale: Python scalar multiplying Q.K before bias addition. ``None`` uses
            ``D ** -0.5``.

    Returns:
        Gated attention values ``(*prefix, Q, O)`` on the input device, with dtype
        determined by the PyTorch projection operations and active autocast. A
        nested result preserves the single topology with channel width ``O``.

    Raises:
        ValueError: A required bias or weight is ``None``, or shapes, ranks, devices,
            representations, or nested topologies disagree.
        OOpsUnsupportedError: Attention inputs or nested layouts are unsupported,
            or forward-mode AD is requested through Q/K/V or pair bias, or captured
            CUDA matmul precision no longer matches the active policy.

    Notes:
        All operands share a device. Attention dtype, bias, mask, and precision
        rules follow ``pair_bias_attention``.
        The gate stage preserves its projection and sigmoid rounding boundaries.

        First-order reverse mode differentiates the attention inputs, single, and
        projection weights and biases. Forward-mode tangents confined to single
        and projection parameters are supported, including eager ``torch.func.jvp``.
        Tangents on Q/K/V or pair bias are rejected. Nested attention uses
        token-major packed storage, with single elements matching
        its query lengths and group counts. Dense and supported token-major
        nested calls support ``torch.compile(fullgraph=True)``. Dense query,
        group, and head-channel extents can vary dynamically within the attention
        domain.

    Examples:
        >>> import torch
        >>> from oops import gated_pair_bias_attention
        >>> if torch.cuda.is_available():
        ...     q = torch.ones(1, 2, 16, device="cuda")
        ...     single = torch.zeros(2, 16, device="cuda")
        ...     bias = torch.zeros(1, 2, 2, device="cuda")
        ...     weight = torch.eye(16, device="cuda")
        ...     result = gated_pair_bias_attention(
        ...         single, q, q, q, pair_bias=bias,
        ...         gate_weight=weight, output_weight=weight,
        ...     )
        ...     assert result.shape == (2, 16)
    """
    if pair_bias is None:
        raise ValueError("pair_bias must not be None")
    if gate_weight is None:
        raise ValueError("gate_weight must not be None")
    if output_weight is None:
        raise ValueError("output_weight must not be None")
    if (type(query) is not Tensor or type(single) is not Tensor) and isinstance(query, NestedTensor) != isinstance(
        single, NestedTensor
    ):
        raise ValueError("gated_pair_bias_attention query and single must both be dense or both NestedTensor")
    operands = single, query, key, value, mask, pair_bias, gate_weight, output_weight, gate_bias, output_bias
    primals: tuple[Tensor | NestedTensor, ...] = (query, key, value, pair_bias)
    if compiling_gate_jvp(query) and not any(isinstance(tensor, NestedTensor) for tensor in operands):
        _check_primal_tangents(primals)
        check_gate_output(query, single, gate_weight, output_weight, gate_bias, output_bias)
        require_same_device("gated_pair_bias_attention", *operands)
        return compile_gate_jvp(_dense_gated_jvp, operands, (0, 6, 7, 8, 9), scale)
    if isinstance(query, NestedTensor):
        primals = tuple(operand.values() if isinstance(operand, NestedTensor) else operand for operand in primals)
    jvp_level = _eager_jvp_level()
    if jvp_level is None:
        require_no_forward_mode("gated_pair_bias_attention", *primals)
    else:
        _check_primal_tangents(primals)
    require_same_device("gated_pair_bias_attention", *operands)
    return _execute_gated_pair_bias_attention(*operands, scale, jvp_level=jvp_level)


def _eager_jvp_level() -> int | None:
    if forward_ad._current_level < 0 or is_compiling() or not functorch_transforms_active():
        return None
    interpreter = _functorch.peek_interpreter_stack()
    if interpreter is not None and interpreter.key() == _functorch.TransformType.Jvp:
        return interpreter.level()
    return None


def _check_primal_tangents(primals):
    if has_forward_mode_tangent(*primals):
        raise unsupported("gated_pair_bias_attention", "does not support forward-mode AD on Q/K/V or pair_bias")


def _native_gated_jvp(
    single, query, key, value, mask, bias, gate_weight, output_weight, gate_bias, output_bias, amp_dtype, scale
):
    _check_primal_tangents((query, key, value, bias))
    with torch.autocast(query.device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
        return gated_pair_bias_attention(
            single,
            query,
            key,
            value,
            mask=mask,
            pair_bias=bias,
            gate_weight=gate_weight,
            output_weight=output_weight,
            gate_bias=gate_bias,
            output_bias=output_bias,
            scale=scale,
        )


def _visible_gated_jvp(
    single,
    query,
    key,
    value,
    mask,
    bias,
    gate_weight,
    output_weight,
    gate_bias,
    output_bias,
    amp_dtype,
    scale,
    d_single,
    d_gate,
    d_output,
    d_gate_bias,
    d_output_bias,
    level,
):
    if forward_ad._current_level >= 0:
        with native_autograd():
            _check_primal_tangents((query, key, value, bias))
    operands, directions = unpack_gate_jvp(
        (single, gate_weight, output_weight, gate_bias, output_bias),
        (d_single, d_gate, d_output, d_gate_bias, d_output_bias),
        level,
    )
    top = _functorch.peek_interpreter_stack()
    with torch.autocast(query.device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
        if top is not None and top.key() == _functorch.TransformType.Jvp:
            attention = _primal_attention(query, key, value, mask, bias, scale=scale, level=top.level())
        else:
            attention = _execute_pair_bias_attention(query, key, value, mask, bias, scale)
        return dense_projection_jvp(attention, *operands, None, *directions)


def _meta_gated_jvp(
    single, query, key, value, mask, bias, gate_weight, output_weight, gate_bias, output_bias, amp_dtype, scale
):
    return fake_gate_jvp(single, output_weight, amp_dtype)


_dense_gated_jvp = register_gate_jvp(
    "_dense_gated_jvp",
    "Tensor single, Tensor query, Tensor key, Tensor value, Tensor? mask, Tensor bias, "
    "Tensor gate_weight, Tensor output_weight, Tensor? gate_bias, Tensor? output_bias",
    "ScalarType? amp_dtype, float? scale",
    _native_gated_jvp,
    _visible_gated_jvp,
    _meta_gated_jvp,
    10,
    (0, 6, 7, 8, 9),
)
