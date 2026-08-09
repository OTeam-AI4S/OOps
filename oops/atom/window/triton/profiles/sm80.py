# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import WindowGatherConfig, WindowGatherProblem, WindowGatherRule

WINDOW_GATHER_TARGETS = (
    TargetProfile(
        TargetSelector(backend="cuda", architectures=("sm80",)),
        LaunchProfileDelta[WindowGatherProblem, WindowGatherConfig](
            rules=(
                WindowGatherRule(
                    config=WindowGatherConfig(
                        max_block_channels=64, element_budget=2048, csr_block_points=16, csr_num_warps=4
                    ),
                    dtypes=(torch.float64,),
                ),
            ),
        ),
    ),
)
