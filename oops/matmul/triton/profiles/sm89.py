# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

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
