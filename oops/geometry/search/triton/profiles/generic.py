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

from ..schedule import SearchConfig, SearchProblem, SearchRule

PORTABLE_CONFIG = SearchConfig(
    block_positions=128,
    num_warps=1,
    prepare_block_positions=512,
    prepare_num_warps=4,
    finalize_block_items=512,
    finalize_num_warps=4,
)

SEARCH_PROFILE: LaunchProfile[SearchProblem, SearchConfig] = LaunchProfile(
    default=PORTABLE_CONFIG,
    rules=(
        SearchRule(
            config=replace(
                PORTABLE_CONFIG,
                block_positions=64,
                prepare_block_positions=64,
                prepare_num_warps=2,
                finalize_block_items=256,
                finalize_num_warps=2,
            ),
            max_size=64,
        ),
        SearchRule(
            config=replace(
                PORTABLE_CONFIG,
                block_positions=128,
                prepare_block_positions=128,
                prepare_num_warps=2,
            ),
            max_size=128,
        ),
    ),
)
