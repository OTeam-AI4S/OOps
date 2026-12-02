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

from ..schedule import InterResidueLddtConfig, InterResidueLddtDeltas, InterResidueLddtProblem, LddtCountsRule
from .generic import PORTABLE_CONFIG

# Ada SM89 (80 regs/thread in _count_active_tiles): 8 persistent programs/SM with 4 warps
# raise active occupancy from 16% to 66% across both float32 and float64 coordinates.
_SM89_DEFAULT = replace(PORTABLE_CONFIG, programs_per_multiprocessor=8, count_num_warps=4, block_frames=16)
_SM89_DELTA: LaunchProfileDelta[InterResidueLddtProblem, InterResidueLddtConfig] = LaunchProfileDelta(
    default=_SM89_DEFAULT,
    rules=(
        LddtCountsRule(config=replace(_SM89_DEFAULT, block_frames=1), max_frames=1),
        LddtCountsRule(config=replace(_SM89_DEFAULT, block_frames=4), max_frames=4),
        LddtCountsRule(config=replace(_SM89_DEFAULT, block_frames=8), max_frames=8),
    ),
)

SM89_TARGETS: InterResidueLddtDeltas = (
    TargetProfile(TargetSelector(backend="cuda", architectures=("sm89",)), _SM89_DELTA),
)
