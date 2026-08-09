# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import (
    NormProjectionProblem,
    NormProjectionRule,
    ParameterBackwardConfig,
    RowConfig,
)

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))

FORWARD_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[NormProjectionProblem, RowConfig](
            rules=(
                NormProjectionRule(
                    RowConfig(block_rows=64, num_warps=4, num_stages=1, block_pair_channels=16),
                    projection_dtypes=(torch.float32,),
                    min_pair_channels=257,
                ),
                NormProjectionRule(
                    RowConfig(block_rows=16, num_warps=2, num_stages=1, block_pair_channels=256),
                    projection_dtypes=(torch.bfloat16,),
                    min_pair_channels=257,
                    max_pair_channels=512,
                    max_projection_channels=16,
                ),
                NormProjectionRule(
                    RowConfig(block_rows=64, num_warps=4, num_stages=1, block_pair_channels=64),
                    projection_dtypes=(torch.bfloat16,),
                    min_pair_channels=257,
                ),
            ),
            default=RowConfig(block_rows=32, num_warps=2, num_stages=3),
        ),
    ),
)

INPUT_BACKWARD_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[NormProjectionProblem, RowConfig](
            rules=(
                NormProjectionRule(
                    RowConfig(block_rows=32, num_warps=2, num_stages=1, block_pair_channels=32),
                    projection_dtypes=(torch.float32,),
                    min_pair_channels=257,
                ),
                NormProjectionRule(
                    RowConfig(
                        block_rows=64, num_warps=4, num_stages=1, block_pair_channels=64, block_projection_channels=64
                    ),
                    projection_dtypes=(torch.bfloat16,),
                    min_pair_channels=513,
                ),
                NormProjectionRule(
                    RowConfig(block_rows=16, num_warps=4, num_stages=1, block_pair_channels=512),
                    projection_dtypes=(torch.bfloat16,),
                    min_pair_channels=257,
                    max_pair_channels=512,
                    max_projection_channels=16,
                ),
            ),
            default=RowConfig(block_rows=16, num_warps=2, num_stages=3, block_pair_channels=256),
        ),
    ),
)

PARAMETER_BACKWARD_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[NormProjectionProblem, ParameterBackwardConfig](
            rules=(
                NormProjectionRule(
                    ParameterBackwardConfig(
                        block_rows=32,
                        block_channels=32,
                        num_warps=1,
                        num_stages=1,
                        block_projection_channels=32,
                        max_programs_per_head_tile=4096,
                    ),
                    projection_dtypes=(torch.float32,),
                    min_pair_channels=257,
                    max_projection_channels=32,
                ),
                NormProjectionRule(
                    ParameterBackwardConfig(
                        block_rows=32,
                        block_channels=32,
                        num_warps=2,
                        num_stages=1,
                        block_projection_channels=64,
                        max_programs_per_head_tile=4096,
                    ),
                    projection_dtypes=(torch.float32,),
                    min_pair_channels=257,
                ),
                NormProjectionRule(
                    ParameterBackwardConfig(
                        block_rows=128,
                        block_channels=32,
                        num_warps=4,
                        num_stages=3,
                        block_projection_channels=64,
                        max_programs_per_head_tile=4096,
                    ),
                    projection_dtypes=(torch.bfloat16,),
                    min_pair_channels=513,
                ),
                NormProjectionRule(
                    ParameterBackwardConfig(block_rows=64, block_channels=32, num_warps=1, num_stages=3),
                    projection_dtypes=(torch.bfloat16,),
                    max_pair_channels=512,
                    max_projection_channels=16,
                ),
            ),
            default=ParameterBackwardConfig(block_rows=64, block_channels=64, num_warps=4, num_stages=3),
        ),
    ),
)
