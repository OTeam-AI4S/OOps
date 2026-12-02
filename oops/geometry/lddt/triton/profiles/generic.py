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

from oops.core import LaunchProfile

from ..schedule import InterResidueLddtConfig, InterResidueLddtProblem, LddtCountsRule

PORTABLE_CONFIG = InterResidueLddtConfig(
    block_atoms=16,
    block_frames=16,
    programs_per_multiprocessor=4,
    max_active_tiles=262_144,
    bounds_num_warps=1,
    mark_num_warps=2,
    count_num_warps=2,
)

INTER_RESIDUE_LDDT_PROFILE: LaunchProfile[InterResidueLddtProblem, InterResidueLddtConfig] = LaunchProfile(
    default=PORTABLE_CONFIG,
    rules=(
        LddtCountsRule(config=replace(PORTABLE_CONFIG, block_frames=1), max_frames=1),
        LddtCountsRule(config=replace(PORTABLE_CONFIG, block_frames=4), max_frames=4),
        LddtCountsRule(config=replace(PORTABLE_CONFIG, block_frames=8), max_frames=8),
    ),
)
