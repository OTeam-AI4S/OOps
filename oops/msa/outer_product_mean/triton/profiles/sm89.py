# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import replace

import torch

from oops.core import (
    CoreLaunchContext,
    CoreLaunchRule,
    CoreTileConfig,
    LaunchProfileDelta,
    TargetProfile,
    TargetSelector,
)
from oops.runtime import HALF_DTYPES

from ..schedule import SegmentedOuterProductMeanRule
from .generic import BACKWARD_PAIR_FALLBACK, DUAL_PROJECTION_FALLBACK, SEGMENTED_COUNT_CONFIG, SEGMENTED_OUTER_CONFIG

_SM89 = TargetSelector(backend="cuda", architectures=("sm89",))

PACKED_DUAL_PROJECTION_CONFIG = replace(
    DUAL_PROJECTION_FALLBACK.default,
    name="outer_product_mean_packed_dual_projection_sm89",
    block_channels=64,
    num_warps=8,
)

_BACKWARD_PAIR_HALF = replace(
    BACKWARD_PAIR_FALLBACK.default,
    name="outer_product_mean_backward_pair_half_sm89",
    block_channels=128,
    num_stages=3,
)
BACKWARD_PAIR_HALF_TARGET = TargetProfile(
    _SM89,
    LaunchProfileDelta[CoreLaunchContext, CoreTileConfig](
        rules=(CoreLaunchRule(config=_BACKWARD_PAIR_HALF, dtypes=HALF_DTYPES),)
    ),
)

_TAIL_BF16 = CoreTileConfig("outer_product_mean_tail_bf16_sm89", 128, 128, 32)
TAIL_TARGET = TargetProfile(
    _SM89,
    LaunchProfileDelta[CoreLaunchContext, CoreTileConfig](
        rules=(CoreLaunchRule(_TAIL_BF16, dtypes=(torch.bfloat16,)),)
    ),
)
_SEGMENTED_COUNT = SegmentedOuterProductMeanRule(
    replace(SEGMENTED_COUNT_CONFIG, block_rows=16, block_reduction=64, num_warps=2), dtypes=HALF_DTYPES
)
SEGMENTED_COUNT_TARGETS = (TargetProfile(_SM89, LaunchProfileDelta(rules=(_SEGMENTED_COUNT,))),)
_SEGMENTED_OUTER = SegmentedOuterProductMeanRule(
    replace(SEGMENTED_OUTER_CONFIG, block_rows=128, block_columns=128, min_tiles_per_program=4),
    dtypes=HALF_DTYPES,
)
SEGMENTED_OUTER_TARGETS = (TargetProfile(_SM89, LaunchProfileDelta(rules=(_SEGMENTED_OUTER,))),)
SEGMENTED_LEFT_TARGETS: tuple[TargetProfile[tuple[CoreTileConfig, ...]], ...] = (
    TargetProfile(
        _SM89,
        (
            CoreTileConfig("outer_product_mean_left_compact_sm89", 32, 32, 64, num_warps=2),
            CoreTileConfig("outer_product_mean_left_sm89", 64, 64, 32),
        ),
    ),
)
WEIGHT_TILE_TARGETS = (TargetProfile(_SM89, 128),)
# Forward and backward pair workspaces.
SEGMENTED_WORKSPACE_TARGETS = (TargetProfile(_SM89, (64 << 20, 80 << 20)),)
