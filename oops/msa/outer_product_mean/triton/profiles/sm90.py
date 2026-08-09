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

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector
from oops.runtime import HALF_DTYPES

from ..schedule import SegmentedOuterProductMeanRule
from .generic import SEGMENTED_OUTER_CONFIG, SEGMENTED_PAIR_BACKWARD_CONFIG

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))

_HALF_WIDE_OUTER = SegmentedOuterProductMeanRule(
    replace(SEGMENTED_OUTER_CONFIG, block_rows=128, block_columns=128, num_stages=4, min_tiles_per_program=4),
    dtypes=HALF_DTYPES,
)

_HALF_WIDE_PAIR_BACKWARD = SegmentedOuterProductMeanRule(
    replace(
        SEGMENTED_PAIR_BACKWARD_CONFIG,
        block_rows=64,
        block_columns=128,
        block_reduction=128,
        num_warps=8,
        min_tiles_per_program=4,
    ),
    dtypes=HALF_DTYPES,
)

SEGMENTED_OUTER_TARGETS = (TargetProfile(_SM90, LaunchProfileDelta(rules=(_HALF_WIDE_OUTER,))),)
SEGMENTED_PAIR_BACKWARD_TARGETS = (TargetProfile(_SM90, LaunchProfileDelta(rules=(_HALF_WIDE_PAIR_BACKWARD,))),)
