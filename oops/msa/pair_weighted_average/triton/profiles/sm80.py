# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import replace

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import WeightsConfig, WeightsProblem
from . import generic

_SM80 = TargetSelector(backend="cuda", architectures=("sm80",))

PROJECTION_ROWS_TARGETS = (TargetProfile(_SM80, (64, 64, 16)),)
SPARSE_AFFINE_WORKSPACE_TARGETS = (TargetProfile(_SM80, 64 << 20),)
DENSE_AVERAGE_LAYOUT_TARGETS = (TargetProfile[tuple[int, int, int]](_SM80, (16, 128, 4)),)

WEIGHTS_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[WeightsProblem, WeightsConfig](
            default=replace(generic.WEIGHTS_FALLBACK.default, block_heads=8, block_keys=64)
        ),
    ),
)
