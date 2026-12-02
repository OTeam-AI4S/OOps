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

from numbers import Real

import torch
from danling.tensors import NestedTensor
from torch import Tensor

from oops.runtime import (
    require_cuda,
    require_finite_float,
    require_no_forward_mode,
    require_same_device,
    require_shape,
    require_strided,
    unsupported,
)

from .triton import triton_inter_residue_lddt_counts

_THRESHOLDS = (0.5, 1.0, 2.0, 4.0)


def inter_residue_lddt_counts(
    predicted: Tensor,
    reference: Tensor,
    residue_index: Tensor,
    *,
    cutoff: float = 15.0,
) -> tuple[Tensor, Tensor]:
    r"""Count preserved inter-residue LDDT thresholds across predictions sharing a reference.

    Args:
        predicted: Dense strided CUDA coordinates with shape ``(..., N, 3)`` in
            float32 or float64.
        reference: Same-device, same-dtype reference coordinates with shape
            ``(N, 3)``.
        residue_index: Same-device strided residue labels with shape ``(N,)``
            in int32 or int64.
        cutoff: Finite real strict upper bound on reference distances. The
            comparison uses the coordinate dtype for both distance and cutoff.

    Returns:
        Tuple ``(preserved, contacts)`` of int64 CUDA tensors: ``preserved``
        has the leading batch shape ``(...)`` of ``predicted`` and sums
        satisfied LDDT thresholds per prediction, and ``contacts`` is a scalar
        reference-contact count.

    Raises:
        TypeError: An operand is not a tensor, or ``cutoff`` is not a real
            scalar.
        ValueError: Shapes, label dtype, coordinate dtypes, or devices
            disagree, or ``cutoff`` is not finite.
        OOpsUnsupportedError: Tensor layout, coordinate dtype, device,
            or forward-mode differentiation is unsupported.

    Notes:
        Each unordered pair of atoms with distinct residue labels is evaluated
        once against LDDT thresholds 0.5, 1, 2, and 4, where distance errors
        equal to a threshold count as preserved and non-positive ``cutoff``
        values yield zero counts and zero contacts. A nonfinite reference
        coordinate excludes its pairs from both counts, whereas a nonfinite
        predicted coordinate contributes zero to that prediction's preserved
        count. Operands must reside on an NVIDIA CUDA device with compute
        capability 8.0 or newer; CUDA autocast preserves the input precision,
        ``requires_grad=True`` inputs are accepted and detached because integer
        counts are non-differentiable, and forward-mode AD is unsupported.
        FakeTensor metadata, ``torch.compile(fullgraph=True)``, and CUDA graph
        capture are supported.

    Examples:
        >>> import torch
        >>> from oops import inter_residue_lddt_counts
        >>> if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        ...     reference = torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], device="cuda")
        ...     predicted = reference.unsqueeze(0)
        ...     residue_index = torch.tensor([0, 1], device="cuda")
        ...     preserved, contacts = inter_residue_lddt_counts(predicted, reference, residue_index)
        ...     assert preserved.tolist() == [4] and contacts.item() == 1
    """
    operands = (predicted, reference, residue_index)
    if not all(isinstance(value, Tensor) for value in operands):
        raise TypeError("inter_residue_lddt_counts operands must be tensors")
    if isinstance(cutoff, bool) or not isinstance(cutoff, Real):
        raise TypeError("inter_residue_lddt_counts cutoff must be a real scalar")
    cutoff_value = require_finite_float(cutoff, "inter_residue_lddt_counts cutoff must be finite")
    if any(isinstance(value, NestedTensor) or value.is_nested for value in operands):
        raise unsupported("inter_residue_lddt_counts", "requires dense tensor operands")
    require_strided("inter_residue_lddt_counts", *operands)
    require_same_device("inter_residue_lddt_counts", *operands)
    if predicted.ndim < 2 or reference.ndim != 2 or residue_index.ndim != 1:
        raise ValueError("inter_residue_lddt_counts expects shapes (..., N, 3), (N, 3), and (N,)")
    require_shape(predicted.shape[-1] == 3, "predicted must have final coordinate width three")
    require_shape(reference.shape[-1] == 3, "reference must have final coordinate width three")
    require_shape(predicted.shape[-2] == reference.shape[-2], "predicted and reference atom counts must agree")
    require_shape(reference.shape[-2] == residue_index.shape[0], "one residue label is required per atom")
    if residue_index.dtype not in (torch.int32, torch.int64):
        raise ValueError("inter_residue_lddt_counts labels must use int32 or int64")
    if predicted.dtype != reference.dtype:
        raise ValueError("inter_residue_lddt_counts coordinates must share one dtype")
    if predicted.dtype not in (torch.float32, torch.float64):
        raise unsupported("inter_residue_lddt_counts", "requires float32 or float64 coordinates")
    require_no_forward_mode("inter_residue_lddt_counts", predicted, reference)
    require_cuda("inter_residue_lddt_counts", *operands)
    return triton_inter_residue_lddt_counts(
        predicted.detach(), reference.detach(), residue_index, cutoff_value, _THRESHOLDS
    )
