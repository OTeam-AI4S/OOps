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
from .generic import _LARGE_OUTPUT, _WIDE

_SM89 = TargetSelector(backend="cuda", architectures=("sm89",))

TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[GroupedMMProblem, GroupedMMConfig](
            rules=tuple(
                GroupedMMRule(
                    replace(
                        config,
                        block_inputs=64 if projection else config.block_inputs,
                        project_num_stages=3 if projection else config.project_num_stages,
                        reduction_rows=64,
                        weight_num_warps=8,
                        weight_direct_finish_elements=1024,
                        num_stages=3,
                    ),
                    min_rows_per_group=2 * config.block_rows,
                    min_input_tiles=2 if projection else 1,
                    dtypes=(torch.float16, torch.bfloat16),
                    input_alignment=64 if projection else config.block_inputs,
                    require_unit_or_broadcast_channels=True,
                )
                for projection in (True, False)
                for config in (_LARGE_OUTPUT, _WIDE)
            )
            + tuple(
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
)
