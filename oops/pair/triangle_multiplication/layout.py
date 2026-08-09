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

from math import prod

import torch
from torch import Tensor
from torch._prims_common import is_contiguous

from oops.runtime import copy_cuda_operand, empty_contiguous, is_compiling, require_shape


def _check_mask_broadcast(mask_shape, target, message: str) -> None:
    if len(mask_shape) > len(target):
        raise ValueError(message)
    for size, full in zip(reversed(mask_shape), reversed(target)):
        require_shape((size == 1) | (size == full), message)


@torch.library.custom_op(
    "oops::_triangle_transpose_segmented_mask",
    mutates_args=(),
    device_types="cuda",
)
def _transpose_segmented_mask_op(mask: Tensor, row_offsets: Tensor) -> Tensor:
    from .triton import generic

    return generic._launch_transpose_segmented_mask(mask, row_offsets)


@_transpose_segmented_mask_op.register_fake
def _transpose_segmented_mask_fake(mask: Tensor, row_offsets: Tensor) -> Tensor:
    del row_offsets
    return empty_contiguous(mask.shape, device=mask.device, dtype=mask.dtype)


def _transpose_segmented_mask_setup(ctx, inputs, output) -> None:
    del output
    _mask, row_offsets = inputs
    ctx.save_for_backward(row_offsets)


def _transpose_segmented_mask_backward(ctx, upstream: Tensor) -> tuple[Tensor, None]:
    (row_offsets,) = ctx.saved_tensors
    return _transpose_segmented_mask_op(upstream, row_offsets), None


_transpose_segmented_mask_op.register_autograd(
    _transpose_segmented_mask_backward,
    setup_context=_transpose_segmented_mask_setup,
)

_LAYOUT_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
_LAYOUT_NEGATIVE_DISPATCH.impl("_triangle_transpose_segmented_mask", torch.library.fallthrough_kernel)


def _transpose_mask(mask: Tensor, row_offsets: Tensor, positions: int) -> Tensor:
    del positions
    return _transpose_segmented_mask_op(mask, row_offsets)


def _grouped_pair_shape(pair, packed_rank, live=1):
    if packed_rank:
        return live, prod(pair.shape[:-1], start=live), pair.shape[-1]
    return prod(pair.shape[:-3], start=live), live * pair.shape[-3] * pair.shape[-2], pair.shape[-1]


def _sample_major_pair(pair: Tensor, packed_rank: int) -> Tensor:
    order = (*range(packed_rank, pair.dim() - 1), *range(packed_rank), pair.dim() - 1)
    return pair.permute(order)


def _group_packed_pair(pair, packed_rank, dtype=None):
    shape = _grouped_pair_shape(pair, packed_rank)
    pair = _sample_major_pair(pair, packed_rank)
    if is_compiling():
        target = pair.dtype if dtype is None else dtype
        if target != pair.dtype or not is_contiguous(pair, false_if_dde=True):
            pair = copy_cuda_operand(pair, target)
    else:
        pair = pair.contiguous()
    return pair.reshape(shape)
