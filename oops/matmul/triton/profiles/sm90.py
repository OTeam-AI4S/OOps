# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import replace

import torch

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import GroupedMMConfig, GroupedMMProblem, GroupedMMRule
from .generic import _DEFAULT, _LARGE_OUTPUT, _WIDE

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))

TMA_DIRECT_WEIGHT = (32, 5)

FP8_WEIGHT_ENCODE_ROWS = 32
FP8_WEIGHT_ENCODE_COLUMNS = 128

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
_HOPPER_PANEL = replace(_HOPPER_COOPERATIVE, block_outputs=256, group_m=8)
_HOPPER_TALL = replace(_HOPPER_WIDE, block_rows=128)

TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[GroupedMMProblem, GroupedMMConfig](
            rules=(
                # A single output panel cannot benefit from reordering and halves the grid.
                GroupedMMRule(
                    _HOPPER_PANEL,
                    min_rows_per_group=2 * _HOPPER_PANEL.block_rows,
                    min_input_tiles=16,
                    min_output_tiles=2,
                    dtypes=(torch.float16, torch.bfloat16),
                    input_alignment=8,
                    require_unit_or_broadcast_channels=True,
                ),
                *(
                    GroupedMMRule(
                        config,
                        min_rows_per_group=min_rows,
                        dtypes=(torch.float16, torch.bfloat16),
                        input_alignment=8,
                        output_alignment=alignment,
                        require_unit_or_broadcast_channels=True,
                    )
                    for config, min_rows, alignment in (
                        (_HOPPER_COOPERATIVE, 2 * _HOPPER_COOPERATIVE.block_rows, 128),
                        (_HOPPER_TALL, 2 * _HOPPER_TALL.block_rows, 64),
                        (_HOPPER_COOPERATIVE, 2 * _HOPPER_COOPERATIVE.block_rows, 8),
                        (_HOPPER_LARGE_OUTPUT, 0, 8),
                        (_HOPPER_BASE, 0, 8),
                    )
                ),
                GroupedMMRule(
                    _LARGE_OUTPUT,
                    min_rows_per_group=2 * _LARGE_OUTPUT.block_rows,
                    dtypes=(torch.float16, torch.bfloat16),
                    output_alignment=1,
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
