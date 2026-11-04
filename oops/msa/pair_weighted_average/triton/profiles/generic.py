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

from oops.core import LaunchProfile

from ..schedule import (
    SegmentedPairWeightedAverageConfig,
    SegmentedPairWeightedAverageProblem,
    WeightsConfig,
    WeightsProblem,
)

WEIGHTS_FALLBACK = LaunchProfile[WeightsProblem, WeightsConfig](WeightsConfig(4, 32, 1))
SPARSE_AFFINE_WORKSPACE_BYTES = 16 << 20
PROJECTION_ROWS = (16, 32, 8)
DENSE_AVERAGE_LAYOUT_CONFIG = (16, 128, 4)

SEGMENTED_SOFTMAX_FALLBACK = LaunchProfile[SegmentedPairWeightedAverageProblem, SegmentedPairWeightedAverageConfig](
    SegmentedPairWeightedAverageConfig(16, 32, 4, 1, 2)
)
SEGMENTED_SOFTMAX_BACKWARD_FALLBACK = LaunchProfile[
    SegmentedPairWeightedAverageProblem, SegmentedPairWeightedAverageConfig
](SegmentedPairWeightedAverageConfig(16, 32, 4, 1, 2))
