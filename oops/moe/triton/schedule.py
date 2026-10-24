# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass

import torch

from oops.core import (
    CoreLaunchContext,
    CoreTileConfig,
    LaunchProfile,
    LaunchProfileDelta,
    TargetDescriptor,
    TargetProfile,
    select_core_tile,
)
from oops.core.math import ceil_div, next_power_of_two
from oops.runtime import cuda_device_caps


@dataclass(frozen=True, slots=True)
class RoutingLaunch:
    block_rows: int
    block_channels: int
    block_routes: int
    num_warps: int
    token_programs: int


def select_routing_tile(
    tokens: int,
    channels: int,
    top_k: int,
    device: torch.device,
    profile: LaunchProfile[CoreLaunchContext, CoreTileConfig],
    deltas: tuple[TargetProfile[LaunchProfileDelta[CoreLaunchContext, CoreTileConfig]], ...],
    *,
    dtype: torch.dtype | None = None,
) -> RoutingLaunch:
    context = CoreLaunchContext(
        num_rows=max(1, tokens),
        channels=max(1, channels),
        reduction=max(1, top_k),
        dtype=dtype,
    )
    target: TargetDescriptor = cuda_device_caps(device)
    tile = select_core_tile(context, profile, target=target, target_deltas=deltas)
    assert tile.block_channels is not None and tile.block_reduction is not None
    block_routes = min(tile.block_reduction, next_power_of_two(max(top_k, 1)))
    token_programs = ceil_div(tokens, tile.block_rows) * ceil_div(channels, tile.block_channels)
    return RoutingLaunch(tile.block_rows, tile.block_channels, block_routes, tile.num_warps, token_programs)
