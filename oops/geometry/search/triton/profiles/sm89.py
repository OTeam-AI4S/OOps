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

from ..schedule import SearchConfig, SearchDeltas, SearchProblem, SearchRule
from .generic import PORTABLE_CONFIG

_SM89 = TargetSelector(backend="cuda", architectures=("sm86", "sm87", "sm89", "sm120"))
_SM89_DEFAULT = replace(PORTABLE_CONFIG, block_positions=128, num_warps=1)

# 1:64 FP64 throughput architectures (Ada SM89, GA10x SM86): single-warp CTAs avoid
# multi-warp duplication of scalar FP64 quaternion Newton steps and shared-memory barriers;
# widen only when large structures have fewer paths than SMs.
_SM89_DELTA: LaunchProfileDelta[SearchProblem, SearchConfig] = LaunchProfileDelta(
    default=_SM89_DEFAULT,
    rules=(
        SearchRule(
            config=replace(_SM89_DEFAULT, block_positions=256, num_warps=2),
            min_size=1024,
            max_total_paths=192,
        ),
    ),
)

SM89_TARGETS: SearchDeltas = (TargetProfile(_SM89, _SM89_DELTA),)
