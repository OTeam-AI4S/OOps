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

import torch

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import GroupedMMConfig, GroupedMMProblem, GroupedMMRule
from .generic import _DEFAULT, _LARGE_OUTPUT, _WIDE

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))

_HOPPER_BASE = replace(
    _DEFAULT,
    block_rows=64,
    block_outputs=64,
    block_inputs=32,
    weight_block_outputs=64,
    weight_block_inputs=64,
    reduction_rows=64,
    max_splits=8,
    split_rows=2048,
    project_num_stages=3,
    num_stages=3,
    weight_direct_finish_elements=1024,
)
_HOPPER_WIDE = replace(
    _WIDE,
    block_inputs=64,
    reduction_rows=64,
    max_splits=8,
    split_rows=2048,
    project_num_stages=3,
    num_stages=3,
    weight_direct_finish_elements=1024,
)
_HOPPER_LARGE_OUTPUT = replace(_HOPPER_WIDE, block_outputs=128)
_HOPPER_COOPERATIVE = replace(_HOPPER_LARGE_OUTPUT, block_rows=128, num_warps=8)

TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[GroupedMMProblem, GroupedMMConfig](
            rules=(
                GroupedMMRule(
                    _HOPPER_COOPERATIVE,
                    min_rows_per_group=2 * _HOPPER_COOPERATIVE.block_rows,
                    dtypes=(torch.float16, torch.bfloat16),
                    input_alignment=64,
                    require_unit_or_broadcast_channels=True,
                ),
                GroupedMMRule(
                    _HOPPER_LARGE_OUTPUT,
                    min_rows_per_group=2 * _HOPPER_LARGE_OUTPUT.block_rows,
                    dtypes=(torch.float16, torch.bfloat16),
                    input_alignment=64,
                    require_unit_or_broadcast_channels=True,
                ),
                GroupedMMRule(
                    _HOPPER_WIDE,
                    min_rows_per_group=2 * _HOPPER_WIDE.block_rows,
                    dtypes=(torch.float16, torch.bfloat16),
                    input_alignment=64,
                    require_unit_or_broadcast_channels=True,
                ),
                GroupedMMRule(
                    _HOPPER_BASE,
                    min_rows_per_group=0,
                    dtypes=(torch.float16, torch.bfloat16),
                    input_alignment=8,
                    require_unit_or_broadcast_channels=True,
                ),
                *(
                    GroupedMMRule(
                        replace(config, weight_direct_finish_elements=1024),
                        min_rows_per_group=2 * config.block_rows,
                        min_input_tiles=2,
                        dtypes=(torch.float32,),
                        require_unit_or_broadcast_channels=True,
                    )
                    for config in (_LARGE_OUTPUT, _WIDE)
                ),
            ),
        ),
    ),
)
