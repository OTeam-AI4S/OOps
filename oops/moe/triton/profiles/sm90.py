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

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))

_SM90_ROUTING_512 = CoreTileConfig(
    name="routing_sm90_512", block_rows=2, block_channels=512, block_reduction=32, num_warps=4
)

ROUTING_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[CoreLaunchContext, CoreTileConfig](
            rules=(
                CoreLaunchRule(_SM90_ROUTING_512, min_rows=32, min_channels=512),
                CoreLaunchRule(MOE_ROUTING_WIDE, min_rows=32, min_channels=256),
            ),
        ),
    ),
)
