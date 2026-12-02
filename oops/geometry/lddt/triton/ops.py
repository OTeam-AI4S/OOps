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


@torch.library.custom_op("oops::_inter_residue_lddt_counts_cuda", mutates_args=(), device_types="cuda")
def _inter_residue_lddt_counts(
    predicted: Tensor,
    reference: Tensor,
    residue_index: Tensor,
    cutoff: float,
    thresholds: list[float],
) -> tuple[Tensor, Tensor]:
    return generic._run_forward(predicted, reference, residue_index, cutoff, thresholds)


@_inter_residue_lddt_counts.register_fake
def _inter_residue_lddt_counts_fake(
    predicted: Tensor,
    reference: Tensor,
    residue_index: Tensor,
    cutoff: float,
    thresholds: list[float],
) -> tuple[Tensor, Tensor]:
    del residue_index, cutoff, thresholds
    preserved = torch.empty(predicted.shape[:-2], device=predicted.device, dtype=torch.int64)
    contacts = torch.empty((), device=reference.device, dtype=torch.int64)
    return preserved, contacts


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
_NEGATIVE_DISPATCH.impl("_inter_residue_lddt_counts_cuda", torch.library.fallthrough_kernel)


def triton_inter_residue_lddt_counts(
    predicted: Tensor,
    reference: Tensor,
    residue_index: Tensor,
    cutoff: float,
    thresholds: tuple[float, ...],
) -> tuple[Tensor, Tensor]:
    if plain_tensor_call(predicted, reference, residue_index):
        return generic._run_forward(predicted, reference, residue_index, cutoff, thresholds)
    return _inter_residue_lddt_counts(predicted, reference, residue_index, cutoff, list(thresholds))
