# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from numbers import Real

from danling.tensors import NestedTensor
from torch import Tensor

from oops.runtime import require_nonnegative_real

from .dense import _smoothed_vector_norm_dense
from .nested import _smoothed_vector_norm_nested


def smoothed_vector_norm(
    vectors: Tensor | NestedTensor,
    *,
    eps: float = 1e-8,
    keepdim: bool = False,
) -> Tensor | NestedTensor:
    r"""Compute ``sqrt(sum(vectors**2, dim=-1) + eps)``.

    Args:
        vectors: CPU or CUDA float16, bfloat16, float32, or float64 vectors.
            Dense inputs may be strided. Nested inputs reduce their final
            logical element axis, including when its width varies by sample.
        eps: Finite non-negative real scalar added to the squared norm.
        keepdim: Retain the final vector dimension with length one.

    Returns:
        Norms with the input dtype, device, and leading dimensions. Nested
        outputs preserve the unreduced ragged axes. A retained vector
        dimension is static and has length one.

    Raises:
        TypeError: ``vectors`` is not a tensor, ``eps`` is not a real scalar,
            or ``keepdim`` is not boolean.
        ValueError: ``eps`` is negative or non-finite, or vectors have no axis.
        OOpsUnsupportedError: The dtype, device, or layout is unsupported.

    Notes:
        Reductions run in float64 for float64 inputs and float32 otherwise.
        Output and gradient storage casts follow the input dtype. Zero vectors
        with ``eps=0`` have zero gradient. Empty dimensions are supported.
        Autocast preserves the input dtype. Eager ``torch.func.grad`` and
        ``torch.func.vjp`` are supported. The operator supports full-graph compilation.

    Examples:
        >>> import torch
        >>> from oops import smoothed_vector_norm
        >>> smoothed_vector_norm(torch.tensor([[3.0, 4.0]]), eps=0)
        tensor([5.])
    """
    if isinstance(eps, bool) or not isinstance(eps, Real):
        raise TypeError("smoothed_vector_norm eps must be a real scalar")
    eps = require_nonnegative_real(eps, "smoothed_vector_norm eps must be finite and non-negative")
    if type(keepdim) is not bool:
        raise TypeError("smoothed_vector_norm keepdim must be a bool")
    if isinstance(vectors, NestedTensor):
        return _smoothed_vector_norm_nested(vectors, eps, keepdim)
    return _smoothed_vector_norm_dense(vectors, eps, keepdim)
