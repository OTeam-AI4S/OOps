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
from ..instruction_schedule import InstructionTensorProductConfig, InstructionTensorProductRule
from ..plan_schedule import TensorProductPlanConfig, TensorProductPlanRule
from ..schedule import TensorProductConfig, WeightedTensorProductRule

WEIGHTED_TENSOR_PRODUCT_FALLBACK = TensorProductConfig(
    block_output=32,
    block_k=64,
    block_dim=16,
    fragment_edges=64,
    forward_num_warps=4,
    backward_num_warps=4,
)

WEIGHTED_TENSOR_PRODUCT_WARP = WeightedTensorProductRule(
    replace(WEIGHTED_TENSOR_PRODUCT_FALLBACK, block_k=16, block_output=16, backward_num_warps=1),
    max_reduction=16,
    max_output=16,
)

WEIGHTED_TENSOR_PRODUCT_GENERIC_PROFILE = LaunchProfile(
    default=WEIGHTED_TENSOR_PRODUCT_FALLBACK,
    rules=(
        WEIGHTED_TENSOR_PRODUCT_WARP,
        WeightedTensorProductRule(replace(WEIGHTED_TENSOR_PRODUCT_FALLBACK, block_k=16), max_reduction=16),
        WeightedTensorProductRule(replace(WEIGHTED_TENSOR_PRODUCT_FALLBACK, block_k=32), max_reduction=32),
    ),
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

TENSOR_PRODUCT_PLAN_FALLBACK = TensorProductPlanConfig(block_channels=64)
TENSOR_PRODUCT_PLAN_DENSE = replace(TENSOR_PRODUCT_PLAN_FALLBACK, block_channels=32)
TENSOR_PRODUCT_PLAN_SHARED_WEIGHTS = replace(TENSOR_PRODUCT_PLAN_FALLBACK, persistent_waves=8)
TENSOR_PRODUCT_PLAN_DENSE_SHARED_WEIGHTS = replace(TENSOR_PRODUCT_PLAN_DENSE, persistent_waves=8)

TENSOR_PRODUCT_PLAN_GENERIC_PROFILE = LaunchProfile(
    default=TENSOR_PRODUCT_PLAN_FALLBACK,
    rules=(
        TensorProductPlanRule(
            TENSOR_PRODUCT_PLAN_DENSE_SHARED_WEIGHTS,
            require_dense_mode=True,
            require_shared_weights=True,
        ),
        TensorProductPlanRule(TENSOR_PRODUCT_PLAN_DENSE, require_dense_mode=True),
        TensorProductPlanRule(TENSOR_PRODUCT_PLAN_SHARED_WEIGHTS, require_shared_weights=True),
    ),
)

INSTRUCTION_TENSOR_PRODUCT_FALLBACK = InstructionTensorProductConfig(
    block_out=32,
    block_k=32,
    block_dim=16,
    num_warps=4,
    persistent_waves=16,
)
INSTRUCTION_TENSOR_PRODUCT_COMPACT_OUT = replace(INSTRUCTION_TENSOR_PRODUCT_FALLBACK, block_out=16)
INSTRUCTION_TENSOR_PRODUCT_COMPACT_K = replace(INSTRUCTION_TENSOR_PRODUCT_FALLBACK, block_k=16)
INSTRUCTION_TENSOR_PRODUCT_COMPACT_BOTH = replace(
    INSTRUCTION_TENSOR_PRODUCT_FALLBACK,
    block_out=16,
    block_k=16,
)
INSTRUCTION_TENSOR_PRODUCT_WIDE_K = replace(INSTRUCTION_TENSOR_PRODUCT_FALLBACK, block_k=64)

INSTRUCTION_TENSOR_PRODUCT_GENERIC_PROFILE = LaunchProfile(
    default=INSTRUCTION_TENSOR_PRODUCT_FALLBACK,
    rules=(
        InstructionTensorProductRule(
            replace(INSTRUCTION_TENSOR_PRODUCT_COMPACT_BOTH, persistent_waves=8),
            max_output_channels=16,
            max_reduction=16,
            require_shared_weights=True,
        ),
        InstructionTensorProductRule(
            replace(INSTRUCTION_TENSOR_PRODUCT_COMPACT_OUT, persistent_waves=8),
            max_output_channels=16,
            require_shared_weights=True,
        ),
        InstructionTensorProductRule(
            replace(INSTRUCTION_TENSOR_PRODUCT_COMPACT_K, persistent_waves=8),
            max_reduction=16,
            require_shared_weights=True,
        ),
        InstructionTensorProductRule(
            replace(INSTRUCTION_TENSOR_PRODUCT_WIDE_K, persistent_waves=8),
            min_reduction=64,
            require_shared_weights=True,
        ),
        InstructionTensorProductRule(
            replace(INSTRUCTION_TENSOR_PRODUCT_FALLBACK, persistent_waves=8),
            require_shared_weights=True,
        ),
        InstructionTensorProductRule(
            INSTRUCTION_TENSOR_PRODUCT_COMPACT_BOTH,
            max_output_channels=16,
            max_reduction=16,
        ),
        InstructionTensorProductRule(
            INSTRUCTION_TENSOR_PRODUCT_COMPACT_OUT,
            max_output_channels=16,
        ),
        InstructionTensorProductRule(
            INSTRUCTION_TENSOR_PRODUCT_COMPACT_K,
            max_reduction=16,
        ),
        InstructionTensorProductRule(
            INSTRUCTION_TENSOR_PRODUCT_WIDE_K,
            min_reduction=64,
        ),
    ),
)
