# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import replace

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector
from oops.runtime.weight_gradient import WeightGradientConfig

from ..schedule import WeightsConfig, WeightsProblem
from . import generic

_SM89 = TargetSelector(backend="cuda", architectures=("sm89",))

PROJECTION_ROWS_TARGETS = (TargetProfile(_SM89, (64, 64, 16)),)
SPARSE_AFFINE_WORKSPACE_TARGETS = (TargetProfile(_SM89, 64 << 20),)
DENSE_AVERAGE_LAYOUT_TARGETS = (TargetProfile[tuple[int, int, int]](_SM89, (16, 128, 4)),)
DENSE_ROW_BYTES_TARGETS = (TargetProfile(_SM89, 32),)
DENSE_TILE_ELEMENTS_TARGETS = (TargetProfile(_SM89, 1 << 24),)
DENSE_IEEE_WEIGHT_GRADIENT_TARGETS = (TargetProfile(_SM89, WeightGradientConfig(64, 64, 32, 8, 3)),)

WEIGHTS_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[WeightsProblem, WeightsConfig](
            default=replace(generic.WEIGHTS_FALLBACK.default, block_heads=8, block_keys=64, num_warps=4)
        ),
    ),
)
