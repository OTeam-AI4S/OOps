# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from torch import Tensor
from triton.tools.tensor_descriptor import TensorDescriptor

from oops.core import TargetSelector
from oops.runtime import HALF_DTYPES
from oops.runtime.cuda import can_map_tma_matrix, cuda_device_caps

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))


def matrix_tiles(
    first: Tensor,
    second: Tensor,
    first_block: list[int],
    second_block: list[int],
    *,
    pair_width: int | None = None,
    prefix: int = 0,
) -> tuple[Tensor | TensorDescriptor, Tensor | TensorDescriptor, bool]:
    if first.dtype not in HALF_DTYPES or second.dtype != first.dtype:
        return first, second, False
    if not _SM90.matches(cuda_device_caps(first.device)):
        return first, second, False
    if not first.is_contiguous() or (second.ndim != 2 and not second.is_contiguous()):
        return first, second, False
    # Each weight tile must fall entirely on one side of the token columns.
    if pair_width is not None and prefix != pair_width:
        gap = second.shape[-1] - pair_width
        if prefix % second_block[-1] or gap * second.element_size() % 16:
            return first, second, False
    if first.numel() == 0 or second.numel() == 0:
        return first, second, False
    first_matrix = first.view(-1, first.shape[-1])
    second_matrix = second if second.ndim == 2 else second.view(-1, second.shape[-1])
    if pair_width is not None and prefix == pair_width:
        second_matrix = second_matrix[:, :pair_width]
    if not (can_map_tma_matrix(first_matrix) and can_map_tma_matrix(second_matrix)):
        return first, second, False
    return (
        TensorDescriptor.from_tensor(first_matrix, first_block),
        TensorDescriptor.from_tensor(second_matrix, second_block),
        True,
    )
