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

from oops.runtime import unsupported

from ._metadata import _packed_msa_layout, _prepare_cuda_mask_operand
from .triton import packed_msa_pair_mask, packed_pair_mask


def _pair_mask_from_token_mask_nested(token_mask: NestedTensor) -> NestedTensor:
    if token_mask.dim() != 2:
        raise ValueError("pair_mask_from_token_mask nested elements must have shape (N_i,)")
    packed_values = token_mask.values()
    if not packed_values.is_cuda:
        raise unsupported("pair_mask_from_token_mask", "requires CUDA packed values", device=packed_values.device)
    packed_values = _prepare_cuda_mask_operand(packed_values, "pair_mask_from_token_mask")

    offsets = token_mask.packed_offsets(dtype=torch.int64)
    output_values = packed_pair_mask(packed_values, offsets)
    lengths = offsets[1:] - offsets[:-1]
    if packed_values.ndim == 2:
        lengths = lengths * packed_values.shape[1]
    reference = token_mask if token_mask.batch_first else token_mask.transpose(0, 1)
    output = reference.packed_with_square_lengths(output_values, lengths)
    return output if token_mask.batch_first else output.transpose(0, 1)


def _pair_mask_from_msa_mask_nested(msa_mask: NestedTensor) -> NestedTensor:
    values, sizes, offsets, token_major = _packed_msa_layout(msa_mask, "pair_mask_from_msa_mask")
    output_values = packed_msa_pair_mask(values, sizes, offsets, token_major)
    reference = msa_mask if msa_mask.batch_first else msa_mask.transpose(0, 1)
    output = reference.packed_with_square_lengths(output_values, sizes[:, 1])
    return output if msa_mask.batch_first else output.transpose(0, 1)
