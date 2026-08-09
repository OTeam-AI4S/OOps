# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import replace

from oops.core import CoreLaunchRule, CoreTileConfig, LaunchProfileDelta, TargetProfile, TargetSelector
from oops.runtime import HALF_DTYPES
from oops.runtime.weight_gradient import WeightGradientConfig

from ..schedule import SegmentedOuterProductMeanConfig, SegmentedOuterProductMeanRule
from .generic import (
    BACKWARD_PAIR_FALLBACK,
    CONTRACTION_WORKSPACE_BYTES,
    SEGMENTED_COUNT_CONFIG,
    SEGMENTED_OUTER_CONFIG,
    TAIL_FALLBACK,
)

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))

_TAIL_HALF = replace(
    TAIL_FALLBACK.default,
    name="outer_product_mean_tail_half_sm90",
    block_rows=128,
    block_channels=128,
    block_reduction=64,
    num_stages=3,
)
_BACKWARD_PAIR_HALF = replace(
    BACKWARD_PAIR_FALLBACK.default,
    name="outer_product_mean_backward_pair_half_sm90",
    block_reduction=32,
    num_stages=3,
)
TAIL_TARGETS = (TargetProfile(_SM90, LaunchProfileDelta(rules=(CoreLaunchRule(_TAIL_HALF, dtypes=HALF_DTYPES),))),)
BACKWARD_PAIR_TARGETS = (
    TargetProfile(_SM90, LaunchProfileDelta(rules=(CoreLaunchRule(_BACKWARD_PAIR_HALF, dtypes=HALF_DTYPES),))),
)
WEIGHT_TILE_TARGETS = (TargetProfile(_SM90, 128),)
CAST_WORKSPACE_TARGETS = (TargetProfile(_SM90, 2 * CONTRACTION_WORKSPACE_BYTES),)

_HALF_COUNT = SegmentedOuterProductMeanRule(replace(SEGMENTED_COUNT_CONFIG, block_reduction=128), dtypes=HALF_DTYPES)
SEGMENTED_COUNT_TARGETS = (TargetProfile(_SM90, LaunchProfileDelta(rules=(_HALF_COUNT,))),)

_HALF_WIDE_OUTER = SegmentedOuterProductMeanRule(
    replace(SEGMENTED_OUTER_CONFIG, block_rows=128, block_columns=128, block_reduction=64, min_tiles_per_program=4),
    dtypes=HALF_DTYPES,
)

_HALF_STREAMED_OUTER = replace(_HALF_WIDE_OUTER.config, block_columns=256, num_warps=8)
SEGMENTED_OUTER_TARGETS = (TargetProfile(_SM90, LaunchProfileDelta(rules=(_HALF_WIDE_OUTER,))),)
SEGMENTED_WEIGHT_GRADIENT_TARGETS = (TargetProfile(_SM90, WeightGradientConfig(128, 64, 64, 4, 3)),)
_LEFT = CoreTileConfig("outer_product_mean_left_sm90", 64, 64, 128)
SEGMENTED_LEFT_TARGETS: tuple[TargetProfile[tuple[CoreTileConfig, ...]], ...] = (
    TargetProfile(
        _SM90,
        (
            replace(_LEFT, num_stages=4),
            _LEFT,
            CoreTileConfig("outer_product_mean_left_square_sm90", 128, 128, 64, num_stages=4),
        ),
    ),
)


def outer_tile(
    config: SegmentedOuterProductMeanConfig, depth: int, itemsize: int, shared_memory: int
) -> SegmentedOuterProductMeanConfig:
    # When a full left panel must stream through shared memory, reuse it across more key columns.
    if config == _HALF_WIDE_OUTER.config and depth * config.block_rows * itemsize > shared_memory:
        return _HALF_STREAMED_OUTER
    return config
