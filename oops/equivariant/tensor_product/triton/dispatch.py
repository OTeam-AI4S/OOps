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

from oops.core import TargetSelector
from oops.runtime import cuda_device_caps, cuda_device_context

from .fragments import _launch_fragment_forward
from .generic import _launch_forward
from .schedule import WeightedTensorProductPlan

_FRAGMENT_FORWARD_TARGET = TargetSelector(
    backend="cuda", architectures=("sm80", "sm86", "sm87", "sm89", "sm90", "sm100")
)


def _run_forward(
    features: Tensor,
    basis: Tensor,
    radial_weights: Tensor,
    row_offsets: Tensor,
    inferred_segments: int,
    plan: WeightedTensorProductPlan,
) -> Tensor:
    with cuda_device_context(features.device):
        problem = plan.problem
        out = torch.empty(
            (problem.out_segments, problem.channels_out, problem.dim_out), device=features.device, dtype=problem.dtype
        )
        if not problem.edges or problem.channels_in * problem.dim_in * problem.num_basis == 0:
            return out.zero_()
        if out.numel():
            features, basis, radial_weights = (value.resolve_neg() for value in (features, basis, radial_weights))
            row_offsets = row_offsets.resolve_neg().contiguous()
            target = cuda_device_caps(features.device)
            if _FRAGMENT_FORWARD_TARGET.matches(target):
                _launch_fragment_forward(
                    features,
                    basis,
                    radial_weights,
                    row_offsets,
                    out,
                    inferred_segments,
                    plan,
                    target.resources.multiprocessor_count or 1,
                )
            else:
                _launch_forward(features, basis, radial_weights, row_offsets, out, inferred_segments, plan)
        return out
