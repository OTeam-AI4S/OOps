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
from torch import Tensor

from oops.runtime.operands import _kernel_operand

from .._mapping import _require_atom_extent_in_bounds, _runtime_shared_mapping
from .._metadata import _empty_dense_windows
from . import generic


def _dense_forward(
    token_pair: Tensor,
    atom_to_token: Tensor,
    atoms_per_token: int | None,
    n_queries: int,
    n_keys: int,
) -> Tensor:
    if token_pair.numel() == 0 or atom_to_token.numel() == 0:
        return _empty_dense_windows(token_pair, atom_to_token, n_queries, n_keys)
    atom_to_token = _kernel_operand(_runtime_shared_mapping(atom_to_token))
    return generic._dense_forward(token_pair, atom_to_token, atoms_per_token, n_queries, n_keys)


def _dense_backward(
    upstream: Tensor,
    atom_to_token: Tensor,
    tokens: int,
    atoms_per_token: int | None,
) -> Tensor:
    if upstream.numel() == 0:
        shape = (*upstream.shape[:-4], tokens, tokens, upstream.shape[-1])
        return upstream.new_zeros(()).expand(shape)
    atom_to_token = _kernel_operand(_runtime_shared_mapping(atom_to_token))
    return generic._dense_backward(upstream, atom_to_token, tokens, atoms_per_token)


def _clamped_extent(valid: Tensor | None, value: int, atoms: int) -> tuple[Tensor | None, int]:
    if valid is None:
        return None, value
    if valid.device.type == "cpu":
        extent = valid.item()
        _require_atom_extent_in_bounds(extent, atoms)
        return None, int(extent)
    return valid.resolve_neg().to(dtype=torch.int64).contiguous(), value


def _clamped_forward(
    token_pair: Tensor,
    atom_to_token: Tensor,
    n_queries: int,
    n_keys: int,
    num_valid_atoms_tensor: Tensor | None,
    num_valid_atoms_value: int,
) -> Tensor:
    if token_pair.numel() == 0 or atom_to_token.numel() == 0:
        return _empty_dense_windows(token_pair, atom_to_token, n_queries, n_keys)
    valid_device, num_valid_atoms_value = _clamped_extent(
        num_valid_atoms_tensor, num_valid_atoms_value, atom_to_token.shape[-1]
    )
    return generic._dense_forward(
        token_pair, atom_to_token, None, n_queries, n_keys, valid_device, num_valid_atoms_value
    )


def _clamped_backward(
    upstream: Tensor,
    atom_to_token: Tensor,
    tokens: int,
    num_valid_atoms_tensor: Tensor | None,
    num_valid_atoms_value: int,
) -> Tensor:
    valid_device, num_valid_atoms_value = _clamped_extent(
        num_valid_atoms_tensor, num_valid_atoms_value, atom_to_token.shape[-1]
    )
    return generic._dense_backward(upstream, atom_to_token, tokens, None, valid_device, num_valid_atoms_value)


def _nested_forward(
    token_pair: Tensor,
    atom_to_token: Tensor,
    token_offsets: Tensor,
    atom_offsets: Tensor,
    packed_metadata: Tensor,
    block_to_sample: Tensor,
    n_queries: int,
    n_keys: int,
    has_num_valid_atoms: bool,
    transpose_pair: bool,
) -> Tensor:
    if token_pair.numel() == 0 or block_to_sample.numel() == 0:
        return torch.empty(
            (block_to_sample.shape[0], n_queries, n_keys, token_pair.shape[-1]),
            device=token_pair.device,
            dtype=token_pair.dtype,
        )
    return generic._nested_forward(
        token_pair,
        _kernel_operand(atom_to_token),
        token_offsets,
        atom_offsets,
        packed_metadata,
        block_to_sample,
        n_queries,
        n_keys,
        has_num_valid_atoms,
        transpose_pair,
    )


def _nested_backward(
    upstream: Tensor,
    atom_to_token: Tensor,
    token_offsets: Tensor,
    atom_offsets: Tensor,
    packed_metadata: Tensor,
    block_to_sample: Tensor,
    pair_positions: int,
    n_queries: int,
    n_keys: int,
    has_num_valid_atoms: bool,
    transpose_pair: bool,
) -> Tensor:
    if upstream.numel() == 0:
        return upstream.new_zeros(()).expand(pair_positions, upstream.shape[-1])
    return generic._nested_backward(
        upstream,
        _kernel_operand(atom_to_token),
        _kernel_operand(token_offsets),
        _kernel_operand(atom_offsets),
        _kernel_operand(packed_metadata),
        _kernel_operand(block_to_sample),
        pair_positions,
        n_queries,
        n_keys,
        has_num_valid_atoms,
        transpose_pair,
    )
