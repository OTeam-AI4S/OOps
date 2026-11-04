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

import torch

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import (
    SegmentedPairWeightedAverageConfig,
    SegmentedPairWeightedAverageProblem,
    SegmentedPairWeightedAverageRule,
    WeightsConfig,
    WeightsProblem,
)
from . import generic

_SM80 = TargetSelector(backend="cuda", architectures=("sm80",))

PROJECTION_ROWS_TARGETS = (TargetProfile(_SM80, (64, 64, 16)),)
SPARSE_AFFINE_WORKSPACE_TARGETS = (TargetProfile(_SM80, 64 << 20),)
DENSE_AVERAGE_LAYOUT_TARGETS = (TargetProfile[tuple[int, int, int]](_SM80, (16, 128, 4)),)

WEIGHTS_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[WeightsProblem, WeightsConfig](
            default=replace(generic.WEIGHTS_FALLBACK.default, block_heads=8, block_keys=64)
        ),
    ),
)


def _packed_targets(config: SegmentedPairWeightedAverageConfig):
    return (
        TargetProfile(
            _SM80,
            LaunchProfileDelta[SegmentedPairWeightedAverageProblem, SegmentedPairWeightedAverageConfig](
                rules=(
                    SegmentedPairWeightedAverageRule(
                        replace(config, block_query=32, block_key=2 * config.block_key),
                        dtypes=(torch.float32, torch.bfloat16),
                        min_msa_rows=32768,
                        min_pair_cells=16384,
                        min_head_size=32,
                        max_head_size=32,
                    ),
                ),
            ),
        ),
    )


SEGMENTED_SOFTMAX_BACKWARD_TARGETS = _packed_targets(generic.SEGMENTED_SOFTMAX_BACKWARD_FALLBACK.default)
SEGMENTED_SOFTMAX_TARGETS = _packed_targets(generic.SEGMENTED_SOFTMAX_FALLBACK.default)
