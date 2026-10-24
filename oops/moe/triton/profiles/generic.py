# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import CoreLaunchContext, CoreLaunchRule, CoreTileConfig, LaunchProfile

NATIVE_ROUTED_SWIGLU_WORKSPACE_BYTES = 1 << 30
FP8_ROUTED_SWIGLU_WORKSPACE_BYTES = 1 << 30
# Limit narrow windows separately from the byte budget to bound routing and projection scratch.
FP8_WORKSPACE_ROUTES = 3 << 18

MOE_ROUTING_DEFAULT = CoreTileConfig(
    name="routing_default", block_rows=4, block_channels=128, block_reduction=32, num_warps=4
)
MOE_ROUTING_WIDE = CoreTileConfig(
    name="routing_wide", block_rows=4, block_channels=256, block_reduction=32, num_warps=8
)

MOE_ROUTING_PROFILE = LaunchProfile[CoreLaunchContext, CoreTileConfig](
    MOE_ROUTING_DEFAULT,
    rules=(CoreLaunchRule(MOE_ROUTING_WIDE, min_rows=64, min_channels=512),),
)

MOE_COMBINE_BACKWARD_PROFILE = LaunchProfile[CoreLaunchContext, CoreTileConfig](
    CoreTileConfig(name="combine_backward", block_rows=4, block_channels=128, block_reduction=32, num_warps=2)
)
