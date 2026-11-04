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

_SM89 = TargetSelector(backend="cuda", architectures=("sm89",))

PROJECTION_ROWS_TARGETS = (TargetProfile(_SM89, (64, 64, 16)),)
SPARSE_AFFINE_WORKSPACE_TARGETS = (TargetProfile(_SM89, 64 << 20),)
DENSE_AVERAGE_LAYOUT_TARGETS = (TargetProfile[tuple[int, int, int]](_SM89, (16, 128, 4)),)
DENSE_TILE_ELEMENTS_TARGETS = (TargetProfile(_SM89, 1 << 24),)

WEIGHTS_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[WeightsProblem, WeightsConfig](
            default=replace(generic.WEIGHTS_FALLBACK.default, block_heads=8, block_keys=64, num_warps=4)
        ),
    ),
)


def _packed_targets(config: SegmentedPairWeightedAverageConfig):
    return (
        TargetProfile(
            _SM89,
            LaunchProfileDelta[SegmentedPairWeightedAverageProblem, SegmentedPairWeightedAverageConfig](
                default=replace(config, block_query=32, block_key=64, num_warps=4, num_stages=2),
                rules=(
                    SegmentedPairWeightedAverageRule(
                        replace(config, block_query=32, block_key=64, num_warps=4, num_stages=2),
                        dtypes=(torch.float16, torch.bfloat16, torch.float32),
                        min_msa_rows=4096,
                        min_pair_cells=4096,
                    ),
                ),
            ),
        ),
    )


SEGMENTED_SOFTMAX_BACKWARD_TARGETS = _packed_targets(generic.SEGMENTED_SOFTMAX_BACKWARD_FALLBACK.default)
SEGMENTED_SOFTMAX_TARGETS = _packed_targets(generic.SEGMENTED_SOFTMAX_FALLBACK.default)
