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
from . import generic

_SM80 = TargetSelector(backend="cuda", architectures=("sm80",))

_FORWARD = LaunchProfileDelta[NormProjectionProblem, RowConfig](
    rules=(
        NormProjectionRule(
            RowConfig(block_rows=16, num_warps=4, num_stages=1),
            projection_dtypes=(torch.bfloat16,),
            min_pair_channels=513,
            max_projection_channels=16,
        ),
        NormProjectionRule(
            RowConfig(block_rows=32, num_warps=4, num_stages=2, block_pair_channels=64),
            projection_dtypes=(torch.bfloat16,),
            min_pair_channels=513,
        ),
        NormProjectionRule(
            RowConfig(16, 2, 1, block_pair_channels=256),
            min_rows=65536,
            projection_dtypes=(torch.float32,),
            min_pair_channels=257,
            max_pair_channels=512,
            max_projection_channels=16,
        ),
        NormProjectionRule(
            config=RowConfig(block_rows=16, num_warps=1, num_stages=1),
            min_rows=512 * 512,
            projection_dtypes=(torch.float16, torch.bfloat16),
            min_pair_channels=64,
            max_pair_channels=64,
            max_projection_channels=16,
        ),
        NormProjectionRule(
            config=RowConfig(block_rows=128, num_warps=4, num_stages=1),
            min_rows=256 * 256,
            projection_dtypes=(torch.float16, torch.bfloat16),
            min_pair_channels=64,
            max_pair_channels=64,
            max_projection_channels=16,
        ),
        NormProjectionRule(
            config=RowConfig(block_rows=16, num_warps=1, num_stages=1),
            projection_dtypes=(torch.float16, torch.bfloat16),
            min_pair_channels=129,
            max_pair_channels=256,
            max_projection_channels=16,
        ),
        NormProjectionRule(
            config=RowConfig(
                block_rows=32,
                num_warps=2,
                num_stages=4,
            ),
            min_rows=512 * 512,
            max_pair_channels=256,
        ),
        NormProjectionRule(
            config=RowConfig(block_rows=32, num_warps=1, num_stages=1),
            min_rows=256 * 256,
            projection_dtypes=(torch.float16, torch.bfloat16),
            min_pair_channels=65,
            max_pair_channels=128,
            max_projection_channels=16,
        ),
    ),
    default=RowConfig(
        block_rows=16,
        num_warps=1,
        num_stages=4,
    ),
)
FORWARD_TARGETS = (TargetProfile(_SM80, _FORWARD),)

_INPUT_BACKWARD = LaunchProfileDelta[NormProjectionProblem, RowConfig](
    rules=(
        NormProjectionRule(
            RowConfig(16, 8, 1, block_pair_channels=1024),
            projection_dtypes=(torch.bfloat16,),
            min_pair_channels=513,
            max_pair_channels=1024,
            max_projection_channels=16,
        ),
        NormProjectionRule(
            RowConfig(block_rows=32, num_warps=4, num_stages=1, block_projection_channels=64),
            projection_dtypes=(torch.bfloat16,),
            min_pair_channels=513,
        ),
        NormProjectionRule(
            RowConfig(16, 2, 2, block_pair_channels=256),
            projection_dtypes=(torch.bfloat16,),
            min_pair_channels=129,
            max_pair_channels=256,
            max_projection_channels=16,
        ),
        NormProjectionRule(
            RowConfig(16, 4, 2, block_pair_channels=512),
            projection_dtypes=(torch.bfloat16,),
            min_pair_channels=257,
            max_pair_channels=512,
            max_projection_channels=16,
        ),
        NormProjectionRule(
            RowConfig(16, 4, 1, block_pair_channels=512),
            min_rows=65536,
            projection_dtypes=(torch.float32,),
            min_pair_channels=257,
            max_pair_channels=512,
            max_projection_channels=16,
        ),
    ),
    default=RowConfig(
        block_rows=16,
        num_warps=2,
        num_stages=3,
    ),
)
INPUT_BACKWARD_TARGETS = (TargetProfile(_SM80, _INPUT_BACKWARD),)

_PARAMETER_BACKWARD = LaunchProfileDelta[NormProjectionProblem, ParameterBackwardConfig](
    rules=(
        NormProjectionRule(
            ParameterBackwardConfig(
                block_rows=32,
                block_channels=128,
                num_warps=4,
                num_stages=2,
                block_projection_channels=64,
                max_programs_per_head_tile=4096,
            ),
            projection_dtypes=(torch.bfloat16,),
            min_pair_channels=513,
        ),
        NormProjectionRule(
            ParameterBackwardConfig(block_rows=64, block_channels=64, num_warps=4, num_stages=3),
            projection_dtypes=(torch.float32,),
            min_pair_channels=257,
            max_pair_channels=512,
            max_projection_channels=16,
        ),
        NormProjectionRule(
            ParameterBackwardConfig(
                block_rows=64,
                block_channels=128,
                num_warps=4,
                num_stages=2,
            ),
            projection_dtypes=(torch.bfloat16,),
            min_pair_channels=385,
            max_pair_channels=512,
            max_projection_channels=16,
        ),
        NormProjectionRule(
            generic.PARAMETER_BACKWARD_FALLBACK.default,
            min_rows=65536,
            projection_dtypes=(torch.bfloat16,),
            min_pair_channels=128,
            max_pair_channels=384,
            max_projection_channels=16,
        ),
    ),
    default=ParameterBackwardConfig(
        block_rows=64,
        block_channels=32,
        num_warps=4,
        num_stages=3,
    ),
)
PARAMETER_BACKWARD_TARGETS = (TargetProfile(_SM80, _PARAMETER_BACKWARD),)
