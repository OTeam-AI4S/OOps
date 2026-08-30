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

from .triton import packed_pair_mask


def _pair_mask_from_token_mask_nested(token_mask: NestedTensor) -> NestedTensor:
    if token_mask.dim() != 2:
        raise ValueError("pair_mask_from_token_mask nested elements must have shape (N_i,)")
    packed_values = token_mask.values()
    token_values = packed_values.bool().contiguous()
    if not token_values.is_cuda:
        raise unsupported("pair_mask_from_token_mask", "requires CUDA packed values", device=token_values.device)

    offsets = token_mask.packed_offsets(dtype=torch.int64)
    output_values = packed_pair_mask(token_values, offsets)
    lengths = offsets[1:] - offsets[:-1]
    if token_values.ndim == 2:
        lengths = lengths * token_values.shape[1]
    reference = token_mask if token_mask.batch_first else token_mask.transpose(0, 1)
    output = reference.packed_with_square_lengths(output_values, lengths)
    return output if token_mask.batch_first else output.transpose(0, 1)
