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

from typing import TypeAlias

import torch
from torch import Tensor
from torch._prims_common import is_contiguous

from oops.runtime import copy_cuda_operand, is_compiling, require_shape, unsupported

from .triton.pair_ops import count_mask_pairs_cuda, extract_mask_pairs_cuda, pack_pair_indices_cuda

LDDTPairIndices: TypeAlias = Tensor | tuple[Tensor, Tensor]


def _require_boolean_square_mask(lddt_mask: Tensor) -> None:
    is_boolean_matrix = lddt_mask.dtype == torch.bool and lddt_mask.ndim == 2
    message = "lddt_mask must be a square boolean pair mask"
    is_square = is_boolean_matrix and lddt_mask.shape[0] == lddt_mask.shape[1]
    if is_boolean_matrix and (is_compiling() or isinstance(is_square, torch.SymBool)):
        require_shape(is_square, message)
    elif not is_square:
        raise ValueError(f"{message}, got dtype {lddt_mask.dtype} and shape {tuple(lddt_mask.shape)}")


def _prepare_mask_distance_indices(mask: Tensor, expected_pairs: int, empty: bool, compiled: bool) -> Tensor:
    if empty or expected_pairs == 0:
        _require_selected_pair_count(_selected_pair_count(mask), expected_pairs, compiled)
        return torch.empty((0, 2), device=mask.device, dtype=torch.int64)
    indices = extract_mask_pairs_cuda(mask).reshape(-1, 2) if mask.is_cuda else torch.nonzero(mask).contiguous()
    _require_selected_pair_count(indices.shape[0], expected_pairs, compiled)
    return indices


@torch.library.custom_op("oops::_empty_lddt_mask_distance_loss", mutates_args=(), device_types="cuda")
def _empty_mask_distance_loss(mask: Tensor, expected_pairs: int, compiled: bool) -> Tensor:
    _require_selected_pair_count(_selected_pair_count(mask), expected_pairs, compiled)
    return torch.ones((), device=mask.device, dtype=torch.float32)


def _pair_index_tensor(pair_indices: LDDTPairIndices, *, materialize: bool = True) -> Tensor:
    if isinstance(pair_indices, tuple):
        if len(pair_indices) != 2:
            raise ValueError("tuple pair_indices must contain exactly (first_atom_index, second_atom_index)")
        first_atom_index, second_atom_index = pair_indices
        if any(index.dtype not in _PAIR_COMPONENT_DTYPES for index in pair_indices):
            raise TypeError("pair_indices tuple tensors must use integer dtypes")
        if first_atom_index.dim() != 1 or second_atom_index.dim() != 1:
            raise ValueError("tuple pair_indices must contain two 1D index tensors of equal length")
        require_shape(
            first_atom_index.numel() == second_atom_index.numel(),
            "tuple pair_indices must contain two 1D index tensors of equal length",
        )
        if not materialize:
            dtype = torch.promote_types(first_atom_index.dtype, second_atom_index.dtype)
            return torch.empty((), device=first_atom_index.device, dtype=dtype).expand(first_atom_index.numel(), 2)
        if first_atom_index.is_cuda:
            if is_compiling():
                return _stack_pair_index_columns(first_atom_index, second_atom_index)
            return pack_pair_indices_cuda(first_atom_index, second_atom_index)
        return torch.stack((first_atom_index, second_atom_index), dim=-1)

    if pair_indices.dim() == 1:
        require_shape(pair_indices.numel() % 2 == 0, "flat pair_indices must contain an even number of atom indices")
    elif pair_indices.dim() == 2:
        require_shape(pair_indices.shape[-1] == 2, "pair_indices matrix must have two columns")
    else:
        raise ValueError(
            "pair_indices must be flat, shaped (N_pair, 2), or a tuple (first_atom_index, second_atom_index)"
        )
    if materialize:
        if pair_indices.is_cuda and is_compiling():
            return (
                pair_indices
                if is_contiguous(pair_indices, false_if_dde=True)
                else copy_cuda_operand(pair_indices, pair_indices.dtype)
            )
        return pair_indices.contiguous()
    return pair_indices.unflatten(0, (-1, 2)) if pair_indices.dim() == 1 else pair_indices


def _selected_pair_count(mask: Tensor) -> int:
    if mask.numel() == 0:
        return 0
    if mask.is_cuda:
        return count_mask_pairs_cuda(mask)
    slices = tuple(slice(None, 1) if stride == 0 else slice(None) for stride in mask.stride())
    distinct = mask[slices]
    return int(torch.count_nonzero(distinct).item()) * (mask.numel() // distinct.numel())


def _require_selected_pair_count(pairs: int, expected_pairs: int, compiled: bool) -> None:
    message = "pair mask and distances have incompatible shapes"
    if compiled:
        torch._check(pairs == expected_pairs, lambda: message)
    elif pairs != expected_pairs:
        raise unsupported("smooth_lddt_loss_sparse", message, selected_pairs=pairs, distance_pairs=expected_pairs)


@_empty_mask_distance_loss.register_fake
def _empty_mask_distance_loss_fake(mask: Tensor, expected_pairs: int, compiled: bool) -> Tensor:
    return torch.empty((), device=mask.device, dtype=torch.float32)


_PAIR_COMPONENT_DTYPES = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
    torch.uint16,
    torch.uint32,
    torch.uint64,
)


@torch.library.custom_op("oops::_stack_lddt_pair_indices", mutates_args=(), device_types="cuda")
def _stack_pair_index_columns(first: Tensor, second: Tensor) -> Tensor:
    return pack_pair_indices_cuda(first, second)


@_stack_pair_index_columns.register_fake
def _stack_pair_index_columns_fake(first: Tensor, second: Tensor) -> Tensor:
    dtype = torch.promote_types(first.dtype, second.dtype)
    return torch.empty((first.numel(), 2), device=first.device, dtype=dtype)


_PAIR_INDEX_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
_PAIR_INDEX_NEGATIVE_DISPATCH.impl("_stack_lddt_pair_indices", torch.library.fallthrough_kernel)
