# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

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
        inputs with a fixed normalization width.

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
