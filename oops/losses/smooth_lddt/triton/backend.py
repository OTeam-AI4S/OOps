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

from torch import Tensor

from oops.core import TargetSelector
from oops.runtime import cuda_device_caps

from . import generic, sm89

_SM89 = TargetSelector(backend="cuda", architectures=("sm89",))


def _dense_forward(
    predicted_coordinates: Tensor,
    true_coordinates: Tensor,
    is_nucleotide: Tensor,
    coordinates_mask: Tensor,
    nucleic_acid_cutoff: float,
    other_cutoff: float,
    multiplicity: int,
    per_sample: bool,
    return_pair_weights: bool,
) -> tuple[Tensor, Tensor]:
    target = cuda_device_caps(predicted_coordinates.device)
    accumulate = sm89.accumulate_dense if _SM89.matches(target) else generic._accumulate_dense
    return generic._run_smooth_lddt_loss_dense(
        predicted_coordinates,
        true_coordinates,
        is_nucleotide,
        coordinates_mask,
        nucleic_acid_cutoff,
        other_cutoff,
        target,
        accumulate,
        multiplicity=multiplicity,
        per_sample=per_sample,
        return_pair_weights=return_pair_weights,
    )
