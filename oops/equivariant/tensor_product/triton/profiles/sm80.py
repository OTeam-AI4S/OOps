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

from dataclasses import replace

from oops.core import LaunchProfile, TargetProfile, TargetSelector

from ..coupling_schedule import CouplingTensorProductRule
from .generic import (
    COUPLING_TENSOR_PRODUCT_FALLBACK,
    COUPLING_TENSOR_PRODUCT_SHARED_WIDE_OUTPUT,
    COUPLING_TENSOR_PRODUCT_WIDE_CHANNELS,
    WEIGHTED_TENSOR_PRODUCT_FALLBACK,
)

_SM80 = TargetSelector(backend="cuda", architectures=("sm80",))
WEIGHTED_TENSOR_PRODUCT_TARGETS = (
    TargetProfile(
        _SM80,
        replace(
            WEIGHTED_TENSOR_PRODUCT_FALLBACK,
            forward_num_warps=2,
            grad_features_basis_num_warps=2,
            grad_radial_num_warps=2,
        ),
    ),
)

DENSE_NUM_WARPS_TARGETS = (TargetProfile(_SM80, 2),)

COUPLING_TENSOR_PRODUCT_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfile(
            default=replace(COUPLING_TENSOR_PRODUCT_FALLBACK, num_warps=2, persistent_waves=12),
            rules=(
                CouplingTensorProductRule(
                    replace(COUPLING_TENSOR_PRODUCT_SHARED_WIDE_OUTPUT, num_warps=4, persistent_waves=8),
                    min_channels=16,
                    require_shared_weights=True,
                    max_output_channels=64,
                ),
                CouplingTensorProductRule(
                    replace(COUPLING_TENSOR_PRODUCT_WIDE_CHANNELS, num_warps=4),
                    min_channels=96,
                ),
            ),
        ),
    ),
)
