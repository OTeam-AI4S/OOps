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

import math

from danling.tensors import NestedTensor
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    require_same_device,
    require_shape,
    require_shape_match,
    require_strided,
)

from .empty import _empty_factorized_linear
from .execution import _fused_forward
from .nested import _factorized_linear_nested
from .precision import _defer_factorized_layout, _factorized_linear_prepared_dtype, _prepare_factorized_linear_operand


def factorized_linear(
    pair_features: Tensor | NestedTensor,
    token_features: Tensor | NestedTensor,
    weight: Tensor,
    bias: Tensor | None = None,
    *,
    pair_prefix_size: int,
) -> Tensor | NestedTensor:
    r"""Apply a packed linear projection to pair and token features.

    The packed weight column order is ``[pair_prefix, token_i, token_j,
    pair_suffix]``. Token projections broadcast along their respective pair axes.

    Args:
        pair_features: Dense ``(*prefix, N, N, P)`` pair features or
            DanLing ``NestedTensor`` elements ``(*static_prefix, N_i, N_i, P)``.
        token_features: Dense ``(*prefix, N, T)`` token features or matching nested
            ``(*static_prefix, N_i, T)`` elements, on the pair device.
        weight: Projection matrix ``(C, P + 2 * T)`` in packed column
            order, on the input device.
        bias: Optional bias ``(C,)`` on the input device.
        pair_prefix_size: Number of pair-feature columns preceding the token
            columns, between zero and ``P`` inclusive.

    Returns:
        Projected pairs ``(*prefix, N, N, C)`` on the input device in the prepared
        projection dtype. Nested results preserve the pair topology with channel
        width ``C``.

    Raises:
        ValueError: Shapes, devices, prefix size, dense/nested representations, or
            nested topologies disagree.
        OOpsUnsupportedError: A nonempty call is outside the CUDA dtype, layout,
            or launch domain, or native matmul precision changes during an execution.

    Notes:
        Operands are strided CUDA float16, bfloat16, or float32 and share one
        dtype outside autocast. CUDA FP16/BF16 autocast casts eligible floating
        operands to its target dtype; gradients return through casts to master
        parameters. Empty outputs preserve their public shape, dtype, and zero
        autograd dependencies, including outside the nonempty CUDA domain.
        There is no reference fallback for unsupported nonempty calls.

        First-order reverse mode and eager ``torch.func`` JVP/Grad are supported.
        Dense and nested first-order reverse mode support dynamic fullgraph
        compilation. Compiled forward-mode AD is unsupported. For nonempty calls,
        PyTorch's scoped FP32 and relevant FP16/BF16 native matmul controls must
        remain unchanged throughout forward/backward or forward/JVP, including
        cached compiled backward. Nested token broadcasts and their gradients stay local to each
        sample and static-prefix entry; shared parameter gradients sum over them.
        Nested operands may arrange their packed axes or batch position independently.

    Examples:
        >>> import torch
        >>> from oops import factorized_linear
        >>> if torch.cuda.is_available():
        ...     pairs = torch.ones(1, 2, 2, 16, device="cuda")
        ...     tokens = torch.ones(1, 2, 16, device="cuda")
        ...     weight = torch.ones(8, 48, device="cuda")
        ...     result = factorized_linear(pairs, tokens, weight, pair_prefix_size=8)
        ...     assert result.shape == (1, 2, 2, 8)
    """
    if isinstance(pair_features, NestedTensor):
        if not isinstance(token_features, NestedTensor):
            raise ValueError("factorized_linear pair_features and token_features must both use NestedTensor")
        return _factorized_linear_nested(pair_features, token_features, weight, bias, pair_prefix_size)
    if isinstance(token_features, NestedTensor):
        raise ValueError("factorized_linear pair_features and token_features must both use NestedTensor")

    _check_shapes(pair_features, token_features, weight, bias, pair_prefix_size)
    require_same_device("factorized_linear", pair_features, token_features, weight, bias)
    require_strided("factorized_linear", pair_features, token_features, weight, bias)

    operands = (
        (pair_features, token_features, weight) if bias is None else (pair_features, token_features, weight, bias)
    )
    dtype = _factorized_linear_prepared_dtype(operands)
    output_shape = (*pair_features.shape[:-1], weight.shape[0])
    if statically_known_true(math.prod(output_shape) == 0):
        return _empty_factorized_linear(pair_features, token_features, weight, bias, output_shape, dtype)
    if _defer_factorized_layout(pair_features):
        return _fused_forward(pair_features, token_features, weight, bias, pair_prefix_size, prepared_dtype=dtype)

    prepared = tuple(_prepare_factorized_linear_operand(tensor, dtype) for tensor in operands)
    pair_features, token_features, weight = prepared[:3]
    bias = None if bias is None else prepared[3]
    return _fused_forward(pair_features, token_features, weight, bias, pair_prefix_size)


def _check_shapes(
    pair_features: Tensor,
    token_features: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    pair_prefix_size: int,
) -> None:
    if pair_features.dim() < 3:
        raise ValueError("pair_features must have shape (..., N, N, P)")
    if token_features.dim() < 2:
        raise ValueError("token_features must have shape (..., N, T)")
    if weight.dim() != 2:
        raise ValueError("weight must have shape (C, P + 2 * T)")
    pair_shape, token_shape = pair_features.shape, token_features.shape
    require_shape(pair_shape[-3] == pair_shape[-2], "pair_features must be square over its two token dimensions")
    require_shape_match(
        token_shape[:-1], pair_shape[:-2], "pair_features and token_features must have matching prefix and token count"
    )
    require_shape(weight.shape[1] == pair_shape[-1] + 2 * token_shape[-1], "weight.shape[1] must equal P + 2 * T")
    require_shape(pair_prefix_size >= 0, "pair_prefix_size must be between 0 and P")
    require_shape(pair_prefix_size <= pair_shape[-1], "pair_prefix_size must be between 0 and P")
    if bias is not None:
        require_shape_match(bias.shape, (weight.shape[0],), "bias must have shape (C,)")
