# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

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
