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

from oops.runtime import plain_tensor_call

from . import generic


@torch.library.custom_op("oops::_affine_gap_alignment_cuda", mutates_args=(), device_types="cuda")
def _affine_gap_alignment(
    similarity: Tensor,
    predicted_length: Tensor,
    reference_length: Tensor,
    gap: float,
) -> Tensor:
    return generic._run_forward(similarity, predicted_length, reference_length, gap)


@_affine_gap_alignment.register_fake
def _affine_gap_alignment_fake(
    similarity: Tensor,
    predicted_length: Tensor,
    reference_length: Tensor,
    gap: float,
) -> Tensor:
    del predicted_length, reference_length, gap
    return torch.empty((*similarity.shape[:-2], similarity.shape[-1]), dtype=torch.int64, device=similarity.device)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
_NEGATIVE_DISPATCH.impl("_affine_gap_alignment_cuda", torch.library.fallthrough_kernel)


def triton_affine_gap_alignment(
    similarity: Tensor,
    predicted_length: Tensor,
    reference_length: Tensor,
    gap: float,
) -> Tensor:
    if plain_tensor_call(similarity, predicted_length, reference_length):
        return generic._run_forward(similarity, predicted_length, reference_length, gap)
    return _affine_gap_alignment(similarity, predicted_length, reference_length, gap)
