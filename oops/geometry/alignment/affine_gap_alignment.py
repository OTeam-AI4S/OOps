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
    is_compiling,
    require_cuda,
    require_no_forward_mode,
    require_same_device,
    require_shape_match,
    require_strided,
    unsupported,
)

from .triton import triton_affine_gap_alignment

_MAX_GAP = torch.finfo(torch.float32).max


def affine_gap_alignment(
    similarity: Tensor,
    predicted_length: Tensor,
    reference_length: Tensor,
    gap: float,
) -> Tensor:
    r"""Trace a maximum-score monotone affine-gap alignment over pair similarities.

    Args:
        similarity: Dense strided CUDA float32 or float64 scores with shape
            ``(..., M, N)``.
        predicted_length: Same-device strided int32 or int64 active predicted
            lengths with shape ``(...)``.
        reference_length: Same-device strided int32 or int64 active reference
            lengths with shape ``(...)``.
        gap: Finite real gap-opening score within the float32 range.

    Returns:
        Same-device int64 predicted indices with shape ``(..., N)``, containing
        ``-1`` for unmatched reference positions and positions at or beyond the
        clamped ``reference_length``.

    Raises:
        TypeError: An operand is not a tensor, or ``gap`` is not a real scalar.
        ValueError: Shapes, length dtypes, devices, or the ``gap`` range are
            invalid.
        OOpsUnsupportedError: Tensor dtype, layout, device, or forward-mode
            differentiation is unsupported.

    Notes:
        Each sample clamps ``predicted_length`` to ``[0, M]`` and
        ``reference_length`` to ``[0, N]``, ignoring scores outside that active
        prefix and returning ``-1`` across the row whenever either clamped
        length is zero. Within the active block, finite values and ``-inf`` are
        supported: a match adds its similarity score, the first skip after a
        match opens a gap by adding ``gap`` once, further contiguous skips in
        either direction add zero until the next match, and leading boundary
        skips add ``gap`` per skipped item. Ties prefer a match, then skipping
        a reference position, then skipping a predicted position, and opening a
        gap wins ties over extending one in the same skip direction. Boundary
        scores use ``similarity.dtype``, interior gap openings cast a float32
        ``gap`` to ``similarity.dtype``, CUDA autocast preserves these
        precisions, ``requires_grad=True`` on ``similarity`` is accepted and
        detached because index outputs carry no gradients, forward-mode AD is
        unsupported, and execution requires NVIDIA CUDA compute capability 8.0
        or newer with FakeTensor and ``torch.compile(fullgraph=True,
        dynamic=True)`` support.

    Examples:
        >>> import torch
        >>> from oops import affine_gap_alignment
        >>> if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        ...     scores = torch.tensor([[2.0, -1.0, -1.0], [-1.0, 2.0, -1.0]], device="cuda")
        ...     predicted_len = torch.tensor(2, device="cuda")
        ...     reference_len = torch.tensor(3, device="cuda")
        ...     assert affine_gap_alignment(scores, predicted_len, reference_len, -0.5).tolist() == [0, 1, -1]
    """
    name = "affine_gap_alignment"
    operands = (similarity, predicted_length, reference_length)
    if not all(isinstance(tensor, Tensor) for tensor in operands):
        raise TypeError("affine_gap_alignment operands must be tensors")
    if isinstance(gap, bool) or not isinstance(gap, Real):
        raise TypeError("affine_gap_alignment gap must be a real scalar")
    try:
        gap_value = float(gap)
    except OverflowError as error:
        raise ValueError("affine_gap_alignment gap must be finite and within the float32 range") from error
    if is_compiling():
        torch._check(gap_value >= -_MAX_GAP)
        torch._check(gap_value <= _MAX_GAP)
    elif not -_MAX_GAP <= gap_value <= _MAX_GAP:
        raise ValueError("affine_gap_alignment gap must be finite and within the float32 range")
    if any(isinstance(tensor, NestedTensor) or tensor.is_nested for tensor in operands):
        raise unsupported(name, "requires strided tensor operands")
    require_strided(name, *operands)
    if similarity.ndim < 2:
        raise ValueError("affine_gap_alignment requires two trailing score axes")
    for lengths in (predicted_length, reference_length):
        require_shape_match(lengths.shape, similarity.shape[:-2], "alignment lengths must match the score batch shape")
        if lengths.dtype not in (torch.int32, torch.int64):
            raise ValueError("affine_gap_alignment lengths must use int32 or int64")
    if similarity.dtype not in (torch.float32, torch.float64):
        raise unsupported(name, "requires float32 or float64 scores")
    require_no_forward_mode(name, similarity)
    require_same_device(name, *operands)
    require_cuda(name, *operands)
    return triton_affine_gap_alignment(similarity.detach(), predicted_length, reference_length, gap_value)
