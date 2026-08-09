# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch

from oops.core import LaunchProfile

from ..schedule import WindowGatherConfig, WindowGatherProblem, WindowGatherRule

PORTABLE_DEFAULT = WindowGatherConfig(max_block_channels=256, element_budget=4096, csr_block_points=32, csr_num_warps=4)
DOUBLE_CONFIG = WindowGatherConfig(max_block_channels=64, element_budget=2048, csr_block_points=16, csr_num_warps=4)

WINDOW_GATHER_PROFILE = LaunchProfile[WindowGatherProblem, WindowGatherConfig](
    default=PORTABLE_DEFAULT,
    rules=(
        WindowGatherRule(
            config=DOUBLE_CONFIG,
            dtypes=(torch.float64,),
        ),
        WindowGatherRule(
            config=WindowGatherConfig(
                max_block_channels=128, element_budget=2048, csr_block_points=64, csr_num_warps=1
            ),
            backward_only=True,
        ),
    ),
)
