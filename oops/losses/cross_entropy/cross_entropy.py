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

from torch import Tensor

from oops.runtime import (
    require_finite_float,
    require_no_forward_mode,
    require_same_device,
    require_shape,
    require_shape_match,
    unsupported,
)

from .triton import supports_cross_entropy, triton_cross_entropy


def cross_entropy(logits: Tensor, labels: Tensor, *, label_smoothing: float = 0.0) -> Tensor:
    r"""Compute unreduced cross entropy with classes on the final axis.

    Args:
        logits: CUDA float16, bfloat16, or float32 tensor ``(..., C)`` with
            at least one class when rows are present. Empty row domains also
            permit zero classes.
        labels: Integer class indices of shape ``logits.shape[:-1]`` on the logits device.
            Labels must lie in ``[0, C)``; probability and one-hot labels are unsupported.
        label_smoothing: Fraction of target mass distributed uniformly across classes.

    Returns:
        A loss tensor shaped like ``labels``. CUDA half autocast returns float32;
        otherwise the result has the logits dtype.

    Raises:
        ValueError: Devices differ, class-index label shapes disagree, or label smoothing is outside ``[0, 1]``.
        OOpsUnsupportedError: Input device, dtype, shape, layout, or class count is unsupported,
            probability labels are supplied, or logits carry a forward-mode tangent.

    Notes:
        First-order reverse mode differentiates logits; labels are non-differentiable.
        Nonempty operands must use strided layouts. Eager empty row domains also accept sparse layouts.
        Label values are not validated. Out-of-range labels are outside the numerical
        contract. There is no ``ignore_index``. CUDA inputs support
        ``torch.compile(fullgraph=True, dynamic=True)`` over the row dimensions with strided operands.

    Examples:
        >>> import torch
        >>> from oops import cross_entropy
        >>> if torch.cuda.is_available():
        ...     logits = torch.zeros(2, 4, device="cuda")
        ...     labels = torch.tensor([0, 3], device="cuda")
        ...     loss = cross_entropy(logits, labels)
        ...     assert loss.shape == labels.shape and loss.dtype == torch.float32
    """
    require_no_forward_mode("cross_entropy", logits)
    require_same_device("cross_entropy", logits, labels)
    label_smoothing = require_finite_float(label_smoothing, "label_smoothing must be in [0, 1]", nonnegative=True)
    require_shape(label_smoothing <= 1.0, "label_smoothing must be in [0, 1]")

    if labels.ndim == logits.ndim and labels.is_floating_point():
        raise unsupported(
            "cross_entropy",
            "requires integer class indices shaped logits.shape[:-1], not probability labels",
            labels_shape=tuple(labels.shape),
            logits_shape=tuple(logits.shape),
        )
    require_shape_match(labels.shape, logits.shape[:-1], "labels must have shape logits.shape[:-1]")

    if not supports_cross_entropy(logits, labels):
        raise unsupported(
            "cross_entropy",
            "requires CUDA float16/bfloat16/float32 logits with integer labels and strided nonempty operands",
            logits_dtype=logits.dtype,
            labels_dtype=labels.dtype,
            device=logits.device,
            logits_shape=tuple(logits.shape),
        )
    return triton_cross_entropy(logits, labels, label_smoothing=label_smoothing)
