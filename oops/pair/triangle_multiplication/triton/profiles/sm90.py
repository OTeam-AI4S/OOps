# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector
from oops.runtime import HALF_DTYPES

from ..schedule import (
    ContractionTile,
    GemmTile,
    LayerNormBackwardTile,
    LayerNormForwardTile,
    SparseWitnessTile,
    TriangleContractionProblem,
    TriangleContractionRule,
    TriangleGemmProblem,
    TriangleGemmRule,
    TriangleNormProblem,
    TriangleNormRule,
)
from .generic import PROJECTION_WORKSPACE, WIDE_GRADIENT

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))

GRADIENT_TARGETS = (TargetProfile(_SM90, WIDE_GRADIENT),)

PROJECTION_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[TriangleGemmProblem, GemmTile](
            rules=(
                TriangleGemmRule(
                    GemmTile(128, 128, 64, 8, 4, share_activation=True, group_rows=32, workspace=PROJECTION_WORKSPACE),
                    dtypes=HALF_DTYPES,
                    min_rows=128,
                    min_out_channels=128,
                ),
                TriangleGemmRule(
                    GemmTile(64, 64, 32, 4, 3, share_activation=True, workspace=PROJECTION_WORKSPACE),
                    dtypes=HALF_DTYPES,
                ),
            ),
        ),
    ),
)

OUTPUT_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[TriangleGemmProblem, GemmTile](
            rules=(
                TriangleGemmRule(
                    GemmTile(64, 128, 64, 4, 4, group_rows=16),
                    dtypes=HALF_DTYPES,
                    min_rows=128,
                    min_out_channels=256,
                    hidden_width=128,
                ),
                TriangleGemmRule(
                    GemmTile(128, 128, 64, 8, 4, group_rows=16),
                    dtypes=HALF_DTYPES,
                    min_rows=128,
                    min_out_channels=96,
                ),
            ),
        ),
    ),
)

CONTRACTION_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[TriangleContractionProblem, ContractionTile](
            rules=(
                TriangleContractionRule(
                    ContractionTile(128, 128, 64, 2, 4, 3),
                    dtypes=HALF_DTYPES,
                    segmented=True,
                ),
                TriangleContractionRule(
                    ContractionTile(128, 256, 64, 2, 8, 3),
                    dtypes=HALF_DTYPES,
                    segmented=False,
                    min_tokens=128,
                ),
            ),
        ),
    ),
)

LAYER_NORM_FORWARD_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[TriangleNormProblem, LayerNormForwardTile](
            rules=(
                TriangleNormRule(
                    LayerNormForwardTile(max_tile_values=16384, min_rows=8, max_rows=32, num_warps=4),
                    dtypes=HALF_DTYPES,
                    unaligned_position_bytes=16,
                ),
                TriangleNormRule(
                    LayerNormForwardTile(max_tile_values=32768, min_rows=8, max_rows=16, num_warps=8),
                    dtypes=HALF_DTYPES,
                    min_hidden_width=2048,
                ),
            ),
        ),
    ),
)

LAYER_NORM_BACKWARD_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[TriangleNormProblem, LayerNormBackwardTile](
            rules=(
                TriangleNormRule(
                    LayerNormBackwardTile(16, 32, 2, 8, 1, max_tile_values=16384),
                    dtypes=HALF_DTYPES,
                    min_hidden_width=512,
                ),
            ),
        ),
    ),
)

SPARSE_WITNESS_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[TriangleGemmProblem, SparseWitnessTile](
            default=SparseWitnessTile(block_channels=128, block_witnesses=4, num_warps=1),
        ),
    ),
)
