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
)

_SM89 = TargetSelector(backend="cuda", architectures=("sm89",))

DENSE_BLOCK_IN_DIM_TARGETS = (TargetProfile(_SM89, 16),)

COUPLING_TENSOR_PRODUCT_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfile(
            default=replace(COUPLING_TENSOR_PRODUCT_FALLBACK, num_warps=4, persistent_waves=24),
            rules=(
                CouplingTensorProductRule(
                    replace(COUPLING_TENSOR_PRODUCT_SHARED_WIDE_OUTPUT, num_warps=4, persistent_waves=8),
                    min_channels=16,
                    require_shared_weights=True,
                    max_output_channels=64,
                ),
                CouplingTensorProductRule(
                    replace(COUPLING_TENSOR_PRODUCT_WIDE_CHANNELS, num_warps=4, persistent_waves=24),
                    min_channels=65,
                ),
            ),
        ),
    ),
)
