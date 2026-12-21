# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..chain_center_separation_schedule import (
    ChainCenterSeparationConfig,
    ChainCenterSeparationProblem,
    ChainCenterSeparationRule,
)
from ..schedule import (
    LinearFlatBottomConfig,
    LinearFlatBottomProblem,
    LinearFlatBottomRule,
)
from .generic import FAST_FLOAT_DTYPES

_SM89_SELECTOR = TargetSelector(backend="cuda", architectures=("sm89",))

LINEAR_FLAT_BOTTOM_SM89_TARGETS = (
    TargetProfile(
        _SM89_SELECTOR,
        LaunchProfileDelta[LinearFlatBottomProblem, LinearFlatBottomConfig](
            default=LinearFlatBottomConfig(
                block_elements=256,
                num_warps=4,
                persistent_waves=8,
            ),
            rules=(
                LinearFlatBottomRule(
                    config=LinearFlatBottomConfig(
                        block_elements=1024,
                        num_warps=8,
                        persistent_waves=32,
                    ),
                    min_elements=1 << 17,
                    backward=False,
                    dtypes=FAST_FLOAT_DTYPES,
                ),
                LinearFlatBottomRule(
                    config=LinearFlatBottomConfig(
                        block_elements=1024,
                        num_warps=8,
                        persistent_waves=32,
                    ),
                    min_elements=1 << 17,
                    max_rank=1,
                    backward=True,
                    dtypes=FAST_FLOAT_DTYPES,
                ),
                LinearFlatBottomRule(
                    config=LinearFlatBottomConfig(
                        block_elements=256,
                        num_warps=4,
                        persistent_waves=8,
                    ),
                    min_elements=1 << 17,
                    backward=True,
                    dtypes=FAST_FLOAT_DTYPES,
                ),
                LinearFlatBottomRule(
                    config=LinearFlatBottomConfig(
                        block_elements=512,
                        num_warps=8,
                        persistent_waves=8,
                    ),
                    min_elements=1 << 17,
                    dtypes=(torch.float64,),
                ),
            ),
        ),
    ),
)

CHAIN_CENTER_SEPARATION_SM89_TARGETS = (
    TargetProfile(
        _SM89_SELECTOR,
        LaunchProfileDelta[ChainCenterSeparationProblem, ChainCenterSeparationConfig](
            default=ChainCenterSeparationConfig(
                block_atoms=256,
                block_scatter=256,
                max_block_pairs=512,
                atom_warps=4,
                scatter_warps=4,
                persistent_waves=8,
            ),
            rules=(
                ChainCenterSeparationRule(
                    config=ChainCenterSeparationConfig(
                        block_atoms=256,
                        block_scatter=1024,
                        max_block_pairs=512,
                        atom_warps=4,
                        scatter_warps=8,
                        persistent_waves=8,
                    ),
                    min_batch_atoms=1 << 16,
                    dtypes=FAST_FLOAT_DTYPES,
                ),
            ),
        ),
    ),
)
