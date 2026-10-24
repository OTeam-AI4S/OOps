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

from ..schedule import GroupedMMConfig, GroupedMMProblem, GroupedMMRule, GroupedMMSchedule

_DEFAULT = GroupedMMConfig(
    block_rows=32,
    block_outputs=32,
    block_inputs=32,
    weight_block_outputs=32,
    weight_block_inputs=32,
    reduction_rows=32,
    max_splits=32,
    split_rows=256,
    target_weight_elements=4 * 1024 * 1024,
    workspace_bytes=64 * 1024 * 1024,
    num_warps=4,
    num_stages=2,
)
_WIDE = replace(
    _DEFAULT, block_rows=64, block_outputs=64, weight_block_outputs=64, weight_block_inputs=128, split_rows=1024
)
_LARGE_OUTPUT = replace(_WIDE, block_outputs=128)

SCHEDULE = GroupedMMSchedule(
    LaunchProfile[GroupedMMProblem, GroupedMMConfig](
        _DEFAULT,
        rules=(
            GroupedMMRule(_LARGE_OUTPUT, min_rows_per_group=4 * _LARGE_OUTPUT.block_rows),
            GroupedMMRule(_WIDE, min_rows_per_group=4 * _WIDE.block_rows),
        ),
    )
)
