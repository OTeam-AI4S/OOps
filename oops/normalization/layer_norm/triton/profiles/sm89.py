# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import replace

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import PORTABLE_POLICY, BackwardRowTiles, LayerNormLaunchPolicy, LayerNormProblem

_SM89 = TargetSelector(backend="cuda", architectures=("sm89",))

_FORWARD_POLICY = replace(
    PORTABLE_POLICY,
    forward_min_programs=256,
    forward_max_num_warps=8,
)
_BACKWARD_POLICY = replace(
    PORTABLE_POLICY,
    backward_min_programs=256,
    backward_max_num_warps=8,
    backward_max_affine_blocks=1024,
    backward_reduce_block_rows=64,
    backward_reduce_block_columns=16,
    backward_reduce_num_warps=4,
)

FORWARD_TARGETS = (
    TargetProfile(_SM89, LaunchProfileDelta[LayerNormProblem, LayerNormLaunchPolicy](default=_FORWARD_POLICY)),
)
BACKWARD_TARGETS = (
    TargetProfile(_SM89, LaunchProfileDelta[LayerNormProblem, LayerNormLaunchPolicy](default=_BACKWARD_POLICY)),
)

BACKWARD_ROW_TILE_TARGETS: tuple[TargetProfile[BackwardRowTiles | None], ...] = (
    TargetProfile(_SM89, BackwardRowTiles(8192, 32768, 1024, 8)),
)
