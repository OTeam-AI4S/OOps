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

from collections.abc import Iterable

from danling.tensors import NestedTensor
from torch import Tensor

from .dense import _layer_norm_dense
from .nested import _layer_norm_nested


def layer_norm(
    input: Tensor | NestedTensor,
    normalized_shape: int | Iterable[int],
    weight: Tensor | None = None,
    bias: Tensor | None = None,
    *,
    eps: float = 1e-5,
) -> Tensor | NestedTensor:
    r"""Normalize the trailing feature dimensions of CUDA activations.

    Args:
        input: CUDA float16, bfloat16, float32, or float64 tensor, or a nested tensor with
            static normalized element axes. Dense and nested packed values may be strided.
        normalized_shape: Size or sizes of the trailing dimensions to normalize.
        weight: Optional scale with shape ``normalized_shape`` on the input device.
            Strided views are accepted.
        bias: Optional bias with shape ``normalized_shape``, on the input device and in the prepared dtype
            of ``weight`` when both are supplied.
        eps: Stabilizer added to the variance before computing the reciprocal standard deviation.

    Returns:
        Normalized values with the input shape, storage dtype, device, and nested topology.
        Empty normalized axes preserve shape and have zero gradients.

    Raises:
        ValueError: Shapes or devices disagree or nested affine parameters are supplied.
        OOpsUnsupportedError: The device, dtype, shape, or nested layout is
            unsupported, or a forward-mode tangent is supplied.

    Notes:
        Statistics and affine arithmetic accumulate in float32 for narrow inputs and
        in float64 for float64 inputs. The result rounds to the activation dtype.
        For a half activation, supplied affine parameters must use that activation dtype
        or float32. Half affine parameters for a float32 activation
        require CUDA autocast and use float32 arithmetic.
        This function supports first-order and higher-order reverse-mode gradients. Forward-mode AD
        is unsupported. Forward and first-order reverse mode support
        ``torch.compile(fullgraph=True, dynamic=True)`` for dense and packed nested
        inputs with a fixed normalization width. The ``LayerNorm`` module follows
        ``torch.nn.LayerNorm`` outside autocast and preserves the input dtype under CUDA autocast.

    Examples:
        >>> import torch
        >>> from oops import layer_norm
        >>> if torch.cuda.is_available():
        ...     x = torch.ones(2, 8, device="cuda")
        ...     y = layer_norm(x, 8)
        ...     assert y.shape == x.shape and y.dtype == x.dtype
    """
    if type(input) is not Tensor and isinstance(input, NestedTensor):
        return _layer_norm_nested(input, normalized_shape, weight, bias, eps)
    return _layer_norm_dense(input, normalized_shape, weight, bias, eps)
