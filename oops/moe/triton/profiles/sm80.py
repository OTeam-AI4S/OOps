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

_SM80 = TargetSelector(backend="cuda", architectures=("sm80",))

ROUTING_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[CoreLaunchContext, CoreTileConfig](
            rules=(CoreLaunchRule(MOE_ROUTING_WIDE, min_rows=32, min_channels=256),),
        ),
    ),
)
