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

from ..schedule import MaskedKnnBackwardConfig, MaskedKnnConfig, MaskedKnnProblem, MaskedKnnRule

MASKED_KNN_FALLBACK = LaunchProfile[MaskedKnnProblem, MaskedKnnConfig](
    default=MaskedKnnConfig(block_key=256, num_warps=8),
    rules=(
        MaskedKnnRule(MaskedKnnConfig(block_key=4, num_warps=1), max_topk=4, max_total_points=4),
        MaskedKnnRule(MaskedKnnConfig(block_key=8, num_warps=1), max_topk=8, max_total_points=8),
        MaskedKnnRule(MaskedKnnConfig(block_key=16, num_warps=1), max_topk=16, max_total_points=16),
        MaskedKnnRule(MaskedKnnConfig(block_key=32, num_warps=1), max_topk=32, max_total_points=32),
        MaskedKnnRule(MaskedKnnConfig(block_key=64, num_warps=2), max_topk=64, max_total_points=64),
        MaskedKnnRule(MaskedKnnConfig(block_key=128, num_warps=4), max_topk=128, max_total_points=128),
        MaskedKnnRule(MaskedKnnConfig(block_key=256, num_warps=8), max_topk=128, max_total_points=256),
        MaskedKnnRule(MaskedKnnConfig(block_key=512, num_warps=8), max_topk=64),
    ),
)

MASKED_KNN_BACKWARD_ATOMIC_FALLBACK = LaunchProfile[MaskedKnnProblem, MaskedKnnBackwardConfig](
    default=MaskedKnnBackwardConfig(block_edges=128, num_warps=4),
)

MASKED_KNN_BACKWARD_DETERMINISTIC_FALLBACK = LaunchProfile[MaskedKnnProblem, MaskedKnnBackwardConfig](
    default=MaskedKnnBackwardConfig(block_edges=64, num_warps=2),
)
