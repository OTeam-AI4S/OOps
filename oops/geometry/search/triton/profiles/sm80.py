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

_SM80 = TargetSelector(backend="cuda", architectures=("sm80",))
_SM80_DEFAULT = replace(PORTABLE_CONFIG, block_positions=256, num_warps=2)

# Ampere SM80 (1:2 FP64 SIMT throughput): stream coordinates in 256-wide 2-warp tiles
# and widen to 4 warps when path count is small relative to SM count.
_SM80_DELTA: LaunchProfileDelta[SearchProblem, SearchConfig] = LaunchProfileDelta(
    default=_SM80_DEFAULT,
    rules=(SearchRule(config=replace(_SM80_DEFAULT, num_warps=4), min_size=256, max_total_paths=256),),
)

SM80_TARGETS: SearchDeltas = (TargetProfile(_SM80, _SM80_DELTA),)
