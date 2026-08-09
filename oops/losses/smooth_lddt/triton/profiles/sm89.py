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

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import (
    SmoothLddtDenseConfig,
    SmoothLddtDenseProblem,
    SmoothLddtDenseRule,
    SmoothLddtDenseSchedule,
    SmoothLddtMaskConfig,
    SmoothLddtMaskProblem,
    SmoothLddtMaskRule,
    SmoothLddtMaskSchedule,
    SmoothLddtPairDistanceConfig,
    SmoothLddtPairDistanceProblem,
    SmoothLddtPairDistanceRule,
    SmoothLddtPairDistanceSchedule,
    SmoothLddtSparseConfig,
    SmoothLddtSparseProblem,
    SmoothLddtSparseRule,
    SmoothLddtSparseSchedule,
)

_SM89 = TargetSelector(backend="cuda", architectures=("sm89",))

DENSE_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[SmoothLddtDenseProblem, SmoothLddtDenseSchedule](
            rules=(
                SmoothLddtDenseRule(
                    SmoothLddtDenseSchedule(
                        SmoothLddtDenseConfig(
                            block_pairs=256,
                            tile_rows=16,
                            tile_columns=16,
                            row_block_atoms=128,
                            accumulate_num_warps=4,
                            num_warps=4,
                        )
                    ),
                    min_atoms=256,
                    dtypes=(torch.float16, torch.bfloat16, torch.float32),
                ),
            )
        ),
    ),
)

MASK_FORWARD_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[SmoothLddtMaskProblem, SmoothLddtMaskSchedule](
            rules=(
                SmoothLddtMaskRule(
                    SmoothLddtMaskSchedule(SmoothLddtMaskConfig(block_pairs=512, row_block_atoms=128, num_warps=4)),
                    min_atoms=512,
                    dtypes=(torch.float16, torch.bfloat16, torch.float32),
                ),
            )
        ),
    ),
)

PAIR_DISTANCE_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[SmoothLddtPairDistanceProblem, SmoothLddtPairDistanceSchedule](
            rules=(
                SmoothLddtPairDistanceRule(
                    SmoothLddtPairDistanceSchedule(
                        SmoothLddtPairDistanceConfig(
                            forward_block_pairs=512,
                            backward_block_pairs=128,
                            backward_block_rows=1,
                            num_warps=4,
                        )
                    ),
                    min_pairs=1024,
                ),
            )
        ),
    ),
)

SPARSE_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[SmoothLddtSparseProblem, SmoothLddtSparseSchedule](
            rules=(
                SmoothLddtSparseRule(
                    SmoothLddtSparseSchedule(
                        SmoothLddtSparseConfig(
                            forward_block_pairs=128,
                            backward_block_pairs=128,
                            truth_backward_block_pairs=256,
                            backward_block_rows=1,
                            num_warps=4,
                        )
                    ),
                    min_pairs=1024,
                ),
            )
        ),
    ),
)
