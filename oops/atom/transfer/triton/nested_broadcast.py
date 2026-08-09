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
import triton
from torch import Tensor

from oops.runtime import cuda_device_context
from oops.runtime.cuda import launch_program_tiles

from .kernel import _graph_nested_offset_page, _nested_token_to_atom_indices


def _graph_nested_offsets(token_offsets: Tensor, atom_offsets: Tensor, device: torch.device) -> tuple[Tensor, Tensor]:
    with cuda_device_context(device):
        block = 64
        token_values, atom_values = token_offsets.tolist(), atom_offsets.tolist()
        length = len(token_values)
        output = torch.empty((2, length), dtype=torch.int64, device=device)
        for start in range(0, length, block):
            stop = min(start + block, length)
            tok = _encode_graph_offset_page(token_values[start:stop], block)
            atm = _encode_graph_offset_page(atom_values[start:stop], block)
            _graph_nested_offset_page[(1,)](output, tok, atm, length, start, block, num_warps=2)
        return output[0], output[1]


def _encode_graph_offset_page(values: list[int], block: int) -> tuple[int, ...]:
    # By-value parameters outlive the host arrays. Equal scalar type and odd
    # alignment keep the Triton tuple binder from specializing on topology.
    tag = (1 << 63) | 1
    half = block // 2
    lower = sum((value & 1) << i for i, value in enumerate(values[:half]))
    upper = sum((value & 1) << i for i, value in enumerate(values[half:]))
    padded = tuple(value | tag for value in values) + (tag,) * (block - len(values))
    return (*padded, tag | (lower << 1), tag | (upper << 1))


@torch.library.custom_op("oops::_nested_token_to_atom_indices", mutates_args=(), device_types="cuda")
def _build_nested_token_to_atom_indices(mapping: Tensor, token_offsets: Tensor, atom_offsets: Tensor) -> Tensor:
    atoms = mapping.shape[0]
    indices = mapping.new_empty((atoms,))
    if not atoms:
        return indices
    block = 256
    batch = atom_offsets.shape[0] - 1
    mapping = mapping.resolve_neg()
    token_offsets = token_offsets.resolve_neg().contiguous()
    atom_offsets = atom_offsets.resolve_neg().contiguous()
    with cuda_device_context(mapping.device):
        launch_program_tiles(
            _nested_token_to_atom_indices,
            triton.cdiv(atoms, block),
            mapping,
            token_offsets,
            atom_offsets,
            indices,
            atoms,
            mapping.stride(0),
            batch,
            batch.bit_length(),
            block,
            num_warps=4,
        )
    return indices


@torch.library.register_fake(_build_nested_token_to_atom_indices)
def _nested_token_to_atom_indices_fake(mapping: Tensor, token_offsets: Tensor, atom_offsets: Tensor) -> Tensor:
    return mapping.new_empty(mapping.shape)
