# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import (
    ContractionTile,
    GemmTile,
    LayerNormBackwardTile,
    LayerNormForwardTile,
    ProjectionWorkspace,
    SparseWitnessTile,
    TriangleContractionProblem,
    TriangleContractionRule,
    TriangleGemmProblem,
    TriangleGemmRule,
    TriangleNormProblem,
    TriangleNormRule,
)
from .generic import PROJECTION_WORKSPACE, WIDE_GRADIENT

_SM80 = TargetSelector(backend="cuda", architectures=("sm80",))
_FP32_128 = GemmTile(32, 32, 32, 2, 2)


def _wide_gated_rules(
    *, share_activation: bool, workspace: ProjectionWorkspace | None = None
) -> tuple[TriangleGemmRule[GemmTile], ...]:
    # Scalar loads at unaligned strides increase register pressure in the two dots.
    return (
        TriangleGemmRule(
            GemmTile(64, 128, 64, 4, 3, share_activation=share_activation, workspace=workspace),
            dtypes=(torch.bfloat16,),
            min_out_channels=512,
            aligned_channels=16,
        ),
        TriangleGemmRule(
            GemmTile(128, 64, 32, 4, 3, share_activation=share_activation, workspace=workspace),
            dtypes=(torch.bfloat16,),
            min_out_channels=512,
        ),
    )


_WIDE_OUTPUT = _wide_gated_rules(share_activation=False)

GRADIENT_TARGETS = (TargetProfile(_SM80, WIDE_GRADIENT),)

PROJECTION_FORWARD_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[TriangleGemmProblem, GemmTile](
            rules=(
                TriangleGemmRule(_FP32_128, dtypes=(torch.float32,), pair_width=128, hidden_width=128),
                TriangleGemmRule(
                    GemmTile(64, 64, 64, 4, 1, share_activation=True),
                    dtypes=(torch.bfloat16,),
                    pair_width=64,
                    hidden_width=64,
                ),
                TriangleGemmRule(
                    GemmTile(128, 64, 32, 4, 3, share_activation=True),
                    dtypes=(torch.bfloat16,),
                    pair_width=128,
                    hidden_width=128,
                ),
                TriangleGemmRule(
                    GemmTile(128, 64, 32, 4, 3, share_activation=True),
                    dtypes=(torch.bfloat16,),
                    pair_width=256,
                    hidden_width=256,
                ),
                TriangleGemmRule(
                    GemmTile(128, 64, 32, 4, 3, share_activation=True),
                    dtypes=(torch.bfloat16,),
                    pair_width=512,
                    hidden_width=512,
                ),
                *_wide_gated_rules(share_activation=True),
                TriangleGemmRule(
                    GemmTile(64, 64, 32, 4, 3, share_activation=True),
                    dtypes=(torch.bfloat16,),
                ),
                TriangleGemmRule(GemmTile(64, 64, 64, 4, 1), dtypes=(torch.float16,), pair_width=64, hidden_width=64),
                TriangleGemmRule(
                    GemmTile(128, 64, 32, 4, 3), dtypes=(torch.float16,), pair_width=128, hidden_width=128
                ),
                TriangleGemmRule(
                    GemmTile(128, 64, 32, 4, 3), dtypes=(torch.float16,), pair_width=256, hidden_width=256
                ),
            ),
        ),
    ),
)

PROJECTION_BACKWARD_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[TriangleGemmProblem, GemmTile](
            rules=(
                *_wide_gated_rules(share_activation=True, workspace=PROJECTION_WORKSPACE),
                TriangleGemmRule(_FP32_128, dtypes=(torch.float32,), pair_width=128, hidden_width=128),
                TriangleGemmRule(
                    GemmTile(64, 64, 64, 4, 1, share_activation=True, workspace=PROJECTION_WORKSPACE),
                    dtypes=(torch.bfloat16,),
                    pair_width=64,
                    hidden_width=64,
                ),
                TriangleGemmRule(
                    GemmTile(32, 128, 32, 4, 2, share_activation=True, workspace=PROJECTION_WORKSPACE),
                    dtypes=(torch.bfloat16,),
                    pair_width=128,
                    hidden_width=128,
                ),
                TriangleGemmRule(
                    GemmTile(64, 128, 32, 4, 3, share_activation=True, workspace=PROJECTION_WORKSPACE),
                    dtypes=(torch.bfloat16,),
                    min_out_channels=128,
                ),
                TriangleGemmRule(
                    GemmTile(64, 64, 32, 4, 3, share_activation=True, workspace=PROJECTION_WORKSPACE),
                    dtypes=(torch.bfloat16,),
                ),
                TriangleGemmRule(GemmTile(64, 64, 64, 4, 1), dtypes=(torch.float16,), pair_width=64, hidden_width=64),
                TriangleGemmRule(
                    GemmTile(32, 128, 64, 4, 2), dtypes=(torch.float16,), pair_width=128, hidden_width=128
                ),
                TriangleGemmRule(
                    GemmTile(32, 128, 32, 4, 2), dtypes=(torch.float16,), pair_width=256, hidden_width=256
                ),
            ),
        ),
    ),
)

OUTPUT_FORWARD_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[TriangleGemmProblem, GemmTile](
            rules=(
                TriangleGemmRule(_FP32_128, dtypes=(torch.float32,), pair_width=128, hidden_width=128),
                TriangleGemmRule(GemmTile(64, 64, 64, 4, 1), dtypes=(torch.bfloat16,), pair_width=64, hidden_width=64),
                TriangleGemmRule(
                    GemmTile(64, 128, 64, 8, 3), dtypes=(torch.bfloat16,), pair_width=128, hidden_width=128
                ),
                TriangleGemmRule(
                    GemmTile(64, 128, 32, 4, 3), dtypes=(torch.bfloat16,), pair_width=256, hidden_width=256
                ),
                TriangleGemmRule(
                    GemmTile(64, 128, 64, 8, 3), dtypes=(torch.bfloat16,), pair_width=512, hidden_width=512
                ),
                *_WIDE_OUTPUT,
                TriangleGemmRule(GemmTile(64, 64, 64, 4, 1), dtypes=(torch.float16,), pair_width=64, hidden_width=64),
                TriangleGemmRule(
                    GemmTile(128, 32, 32, 4, 3), dtypes=(torch.float16,), pair_width=128, hidden_width=128
                ),
                TriangleGemmRule(
                    GemmTile(64, 128, 32, 4, 3), dtypes=(torch.float16,), pair_width=256, hidden_width=256
                ),
            ),
        ),
    ),
)

OUTPUT_BACKWARD_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[TriangleGemmProblem, GemmTile](
            rules=(
                *_WIDE_OUTPUT,
                TriangleGemmRule(_FP32_128, dtypes=(torch.float32,), pair_width=128, hidden_width=128),
                TriangleGemmRule(GemmTile(64, 64, 64, 4, 1), dtypes=(torch.bfloat16,), pair_width=64, hidden_width=64),
                TriangleGemmRule(
                    GemmTile(64, 128, 64, 8, 3), dtypes=(torch.bfloat16,), pair_width=128, hidden_width=128
                ),
                TriangleGemmRule(
                    GemmTile(64, 128, 64, 8, 3), dtypes=(torch.bfloat16,), pair_width=256, hidden_width=256
                ),
                TriangleGemmRule(GemmTile(64, 64, 32, 4, 3), dtypes=(torch.bfloat16,)),
                TriangleGemmRule(GemmTile(64, 64, 64, 4, 1), dtypes=(torch.float16,), pair_width=64, hidden_width=64),
                TriangleGemmRule(
                    GemmTile(64, 128, 64, 8, 3), dtypes=(torch.float16,), pair_width=256, hidden_width=256
                ),
            ),
        ),
    ),
)

CONTRACTION_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[TriangleContractionProblem, ContractionTile](
            rules=(
                TriangleContractionRule(
                    ContractionTile(128, 128, 64, 1, 4, 3),
                    dtypes=(torch.bfloat16,),
                    min_tokens=128,
                ),
            ),
        ),
    ),
)

LAYER_NORM_FORWARD_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[TriangleNormProblem, LayerNormForwardTile](
            rules=(
                TriangleNormRule(
                    LayerNormForwardTile(max_tile_values=32768, min_rows=8, max_rows=16, num_warps=8),
                    dtypes=(torch.bfloat16,),
                    min_hidden_width=2048,
                ),
            ),
        ),
    ),
)

LAYER_NORM_BACKWARD_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[TriangleNormProblem, LayerNormBackwardTile](
            rules=(
                TriangleNormRule(
                    LayerNormBackwardTile(16, 32, 2, 8, 1, max_tile_values=16384),
                    dtypes=(torch.bfloat16,),
                    min_hidden_width=1024,
                ),
                TriangleNormRule(
                    LayerNormBackwardTile(64, 64, 2, 4, 1), dtypes=(torch.bfloat16,), pair_width=64, hidden_width=64
                ),
                TriangleNormRule(
                    LayerNormBackwardTile(64, 128, 4, 4, 1), dtypes=(torch.bfloat16,), pair_width=128, hidden_width=128
                ),
                TriangleNormRule(
                    LayerNormBackwardTile(32, 64, 2, 4, 2), dtypes=(torch.bfloat16,), pair_width=256, hidden_width=256
                ),
                TriangleNormRule(
                    LayerNormBackwardTile(16, 32, 2, 4, 1), dtypes=(torch.bfloat16,), pair_width=512, hidden_width=512
                ),
                TriangleNormRule(
                    LayerNormBackwardTile(64, 64, 2, 4, 1), dtypes=(torch.float16,), pair_width=64, hidden_width=64
                ),
                TriangleNormRule(
                    LayerNormBackwardTile(32, 128, 4, 4, 1), dtypes=(torch.float16,), pair_width=128, hidden_width=128
                ),
                TriangleNormRule(
                    LayerNormBackwardTile(32, 64, 2, 4, 2), dtypes=(torch.float16,), pair_width=256, hidden_width=256
                ),
            ),
        ),
    ),
)

SPARSE_WITNESS_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[TriangleGemmProblem, SparseWitnessTile](
            default=SparseWitnessTile(block_channels=128, block_witnesses=8, num_warps=1),
        ),
    ),
)

# Scalar BF16 loads raise register pressure on long row reductions.
WEIGHT_BACKWARD_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[TriangleGemmProblem, GemmTile](
            rules=(
                TriangleGemmRule(
                    GemmTile(128, 256, 16, 8, 3),
                    dtypes=(torch.bfloat16,),
                    min_rows=128,
                    min_out_channels=256,
                    unaligned_input_channels=16,
                ),
                TriangleGemmRule(
                    GemmTile(128, 128, 16, 4, 3),
                    dtypes=(torch.bfloat16,),
                    min_rows=128,
                    min_out_channels=96,
                    max_out_channels=255,
                    unaligned_input_channels=16,
                ),
                *WIDE_GRADIENT.rules,
            ),
        ),
    ),
)
