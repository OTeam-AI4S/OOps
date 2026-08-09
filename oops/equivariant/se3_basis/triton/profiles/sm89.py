# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import TargetProfile, TargetSelector

from ..schedule import SE3BasisConfig, SE3BasisSchedule

SE3_BASIS_TARGETS = (
    TargetProfile(
        TargetSelector(backend="cuda", architectures=("sm89",)),
        SE3BasisSchedule(SE3BasisConfig(block_edges=16, grad_block_edges=16, block_cells=32, num_warps=4)),
    ),
)
