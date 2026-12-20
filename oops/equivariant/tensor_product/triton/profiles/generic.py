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

from oops.core import LaunchProfile

from ..coupling_schedule import CouplingTensorProductConfig, CouplingTensorProductRule
from ..schedule import TensorProductConfig

WEIGHTED_TENSOR_PRODUCT_FALLBACK = TensorProductConfig(
    block_channels=16,
    block_in_dim=4,
    block_output=32,
    block_k=64,
    block_dim=16,
    forward_num_warps=4,
    grad_features_basis_num_warps=4,
    grad_radial_num_warps=4,
)

COUPLING_TENSOR_PRODUCT_FALLBACK = CouplingTensorProductConfig()
COUPLING_TENSOR_PRODUCT_WIDE_CHANNELS = replace(COUPLING_TENSOR_PRODUCT_FALLBACK, block_left_channels=128)
COUPLING_TENSOR_PRODUCT_SHARED_WIDE_OUTPUT = replace(
    COUPLING_TENSOR_PRODUCT_FALLBACK,
    block_output_channels=64,
    persistent_waves=8,
)

COUPLING_TENSOR_PRODUCT_GENERIC_PROFILE = LaunchProfile(
    default=COUPLING_TENSOR_PRODUCT_FALLBACK,
    rules=(
        CouplingTensorProductRule(
            COUPLING_TENSOR_PRODUCT_SHARED_WIDE_OUTPUT,
            min_channels=16,
            require_shared_weights=True,
            max_output_channels=64,
        ),
        CouplingTensorProductRule(COUPLING_TENSOR_PRODUCT_WIDE_CHANNELS, min_channels=96),
    ),
)
