# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import (
    CoreLaunchContext,
    CoreLaunchRule,
    CoreTileConfig,
    LaunchProfileDelta,
    TargetProfile,
    TargetSelector,
)

from .generic import MOE_ROUTING_WIDE

_SM89 = TargetSelector(backend="cuda", architectures=("sm89",))

_SM89_ROUTING_VERY_WIDE = CoreTileConfig(
    name="routing_sm89_512", block_rows=1, block_channels=512, block_reduction=32, num_warps=4
)

ROUTING_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[CoreLaunchContext, CoreTileConfig](
            rules=(
                CoreLaunchRule(_SM89_ROUTING_VERY_WIDE, min_rows=64, min_channels=1024),
                CoreLaunchRule(MOE_ROUTING_WIDE, min_rows=32, min_channels=256),
            ),
        ),
    ),
)
