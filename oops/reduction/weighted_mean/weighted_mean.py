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

from oops.runtime import require_no_forward_mode, require_same_device, require_strided, unsupported

from .dense import _weighted_mean_dense


def weighted_mean(values: Tensor | NestedTensor, weights: Tensor | NestedTensor) -> Tensor | NestedTensor:
    r"""Compute the weighted mean over the final observation axis.

    Args:
        values: CPU or CUDA float16, bfloat16, float32, or float64 observations,
            or a DanLing NestedTensor with static or ragged element axes.
        weights: Dense or nested finite coefficients or
            Boolean/integer masks, broadcastable with the observations,
            on the same device. In a mixed dense/nested call, a dense tensor
            with more axes than a nested element includes an explicit batch
            axis at the nested batch position. A scalar or observation vector
            is shared across the batch.

    Returns:
        ``sum(weights * values) / sum(weights)`` after broadcasting, with the
        final axis removed. Floating operands follow ordinary dtype promotion;
        Boolean/integer weights preserve the values' dtype. Empty observations
        or zero total weight return NaN with connected zero gradients for both
        operands. Autocast preserves this dtype contract. Nested inputs reduce
        observations independently per element. Remaining ragged axes are preserved in a
        NestedTensor result. Otherwise the result is dense. Results
        preserve the nested batch position when at least two axes remain.
        Broadcasting must preserve lengths on retained ragged axes. Observation
        lengths must match when both operands use a ragged observation axis.

    Raises:
        ValueError: Devices differ, operands have no observation axis, or nested
            observation lengths disagree.
        RuntimeError: Operand shapes cannot broadcast.
        OOpsUnsupportedError: A dtype, device, storage layout, or AD mode is unsupported.

    Notes:
        The reduction uses float64 when either operand is float64 and float32
        otherwise for weighted products, floating sums, saved statistics and
        gradient accumulation.
        Signed integer weights accumulate their total in int64.
        The returned mean uses the dtype described above and gradients use
        their input dtypes. Nearly cancelling positive and negative terms can
        lose precision.
        Finite observations at zero weight retain their coefficient derivative.
        Nonfinite observations at zero weight are treated as zero, including in
        coefficient gradients. Nonfinite observations at nonzero weight propagate.
        First-order reverse-mode AD and full-graph compilation are supported.
        Forward-mode and higher-order AD are unsupported. Weight values are not
        validated; nonfinite coefficients are outside the contract.

    Examples:
        >>> import torch
        >>> from oops import weighted_mean
        >>> weighted_mean(torch.tensor([2., 8.]), torch.tensor([3., 1.])).item()
        3.5
    """
    require_no_forward_mode("weighted_mean", values, weights)
    require_same_device("weighted_mean", values, weights)
    if values.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise unsupported("weighted_mean", "requires floating observations", dtype=values.dtype)
    if weights.is_complex() or weights.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.bool,
        torch.uint8,
        torch.uint16,
        torch.uint32,
        torch.uint64,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise unsupported("weighted_mean", "requires real floating coefficients or integer masks", dtype=weights.dtype)
    if values.device.type not in ("cpu", "cuda"):
        raise unsupported("weighted_mean", "requires CPU or CUDA observations", device=values.device)
    if isinstance(values, NestedTensor) or isinstance(weights, NestedTensor):
        from .nested import _weighted_mean_nested

        return _weighted_mean_nested(values, weights)
    require_strided("weighted_mean", values, weights)
    if max(values.ndim, weights.ndim) == 0:
        raise ValueError("weighted_mean requires a final observation axis")
    return _weighted_mean_dense(values, weights)
