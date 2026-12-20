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
from ..instruction_schedule import InstructionTensorProductRule
from ..plan_schedule import TensorProductPlanRule
from ..schedule import WeightedTensorProductRule
from .generic import (
    COUPLING_TENSOR_PRODUCT_FALLBACK,
    COUPLING_TENSOR_PRODUCT_SHARED_WIDE_OUTPUT,
    COUPLING_TENSOR_PRODUCT_WIDE_CHANNELS,
    INSTRUCTION_TENSOR_PRODUCT_COMPACT_BOTH,
    INSTRUCTION_TENSOR_PRODUCT_COMPACT_K,
    INSTRUCTION_TENSOR_PRODUCT_COMPACT_OUT,
    INSTRUCTION_TENSOR_PRODUCT_FALLBACK,
    INSTRUCTION_TENSOR_PRODUCT_WIDE_K,
    TENSOR_PRODUCT_PLAN_DENSE,
    TENSOR_PRODUCT_PLAN_FALLBACK,
    WEIGHTED_TENSOR_PRODUCT_FALLBACK,
    WEIGHTED_TENSOR_PRODUCT_WARP,
)

_SM80 = TargetSelector(backend="cuda", architectures=("sm80",))
_SM80_WEIGHTED_DEFAULT = replace(
    WEIGHTED_TENSOR_PRODUCT_FALLBACK,
    forward_num_warps=2,
    backward_num_warps=2,
)
WEIGHTED_TENSOR_PRODUCT_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfile(
            default=_SM80_WEIGHTED_DEFAULT,
            rules=(
                WEIGHTED_TENSOR_PRODUCT_WARP,
                WeightedTensorProductRule(replace(_SM80_WEIGHTED_DEFAULT, block_k=16), max_reduction=16),
                WeightedTensorProductRule(replace(_SM80_WEIGHTED_DEFAULT, block_k=32), max_reduction=32),
            ),
        ),
    ),
)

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

TENSOR_PRODUCT_PLAN_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfile(
            default=replace(TENSOR_PRODUCT_PLAN_FALLBACK, persistent_waves=12),
            rules=(
                TensorProductPlanRule(
                    replace(TENSOR_PRODUCT_PLAN_DENSE, persistent_waves=8),
                    require_dense_mode=True,
                    require_shared_weights=True,
                ),
                TensorProductPlanRule(
                    replace(TENSOR_PRODUCT_PLAN_DENSE, persistent_waves=12),
                    require_dense_mode=True,
                ),
                TensorProductPlanRule(
                    replace(TENSOR_PRODUCT_PLAN_FALLBACK, persistent_waves=8),
                    require_shared_weights=True,
                ),
            ),
        ),
    ),
)

INSTRUCTION_TENSOR_PRODUCT_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfile(
            default=replace(INSTRUCTION_TENSOR_PRODUCT_FALLBACK, persistent_waves=12),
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
                    replace(INSTRUCTION_TENSOR_PRODUCT_COMPACT_BOTH, persistent_waves=12),
                    max_output_channels=16,
                    max_reduction=16,
                ),
                InstructionTensorProductRule(
                    replace(INSTRUCTION_TENSOR_PRODUCT_COMPACT_OUT, persistent_waves=12),
                    max_output_channels=16,
                ),
                InstructionTensorProductRule(
                    replace(INSTRUCTION_TENSOR_PRODUCT_COMPACT_K, persistent_waves=12),
                    max_reduction=16,
                ),
                InstructionTensorProductRule(
                    replace(INSTRUCTION_TENSOR_PRODUCT_WIDE_K, persistent_waves=12),
                    min_reduction=64,
                ),
            ),
        ),
    ),
)
