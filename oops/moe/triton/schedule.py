# OOps
# Copyright (C) 2026-Present  Valhalla Technology

# This file is part of OOps.

# OOps is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# any later version.

# OOps is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://oops.valtech.ai/about/license-faq/>.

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
    select_launch_config,
    validate_positive_parameters,
)
from oops.core._math import _ceil_div, _next_power_of_two
from oops.runtime import cuda_device_caps


@dataclass(frozen=True, slots=True)
class RoutingLaunch:
    block_rows: int
    block_channels: int
    block_routes: int
    num_warps: int
    token_programs: int


@dataclass(frozen=True, slots=True)
class FP8SwiGLUContext:
    hidden: int
    outputs: int
    backward: bool = False
    columnwise_only: bool = False


@dataclass(frozen=True, slots=True)
class FP8SwiGLUConfig:
    amax_rows: int
    amax_max_columns: int
    amax_warps: int
    pack_rows: int
    pack_columns: int
    pack_warps: int
    down_output_block: int
    down_input_block: int

    def __post_init__(self) -> None:
        validate_positive_parameters(**{name: getattr(self, name) for name in self.__dataclass_fields__})


@dataclass(frozen=True, slots=True)
class FP8SwiGLURule:
    config: FP8SwiGLUConfig
    min_hidden: int = 0
    max_hidden: int | None = None
    hidden_alignment: int = 1
    max_outputs: int | None = None
    backward: bool | None = None
    columnwise_only: bool | None = None
    same_128_span: bool = False

    def can_implement(self, context: FP8SwiGLUContext) -> bool:
        if context.hidden < self.min_hidden:
            return False
        if self.max_hidden is not None and context.hidden > self.max_hidden:
            return False
        if context.hidden % self.hidden_alignment != 0:
            return False
        if self.max_outputs is not None and context.outputs > self.max_outputs:
            return False
        if self.backward is not None and context.backward != self.backward:
            return False
        if self.columnwise_only is not None and context.columnwise_only != self.columnwise_only:
            return False
        if self.same_128_span and _ceil_div(context.hidden, 128) * 128 != _ceil_div(context.hidden, 64) * 64:
            return False
        return True

    def is_preferred(self, context: FP8SwiGLUContext) -> bool:
        return self.can_implement(context)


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
    block_routes = min(tile.block_reduction, _next_power_of_two(max(top_k, 1)))
    token_programs = _ceil_div(tokens, tile.block_rows) * _ceil_div(channels, tile.block_channels)
    return RoutingLaunch(tile.block_rows, tile.block_channels, block_routes, tile.num_warps, token_programs)


def select_fp8_swiglu_config(
    context: FP8SwiGLUContext,
    device: torch.device,
    profile: LaunchProfile[FP8SwiGLUContext, FP8SwiGLUConfig],
    deltas: tuple[TargetProfile[LaunchProfileDelta[FP8SwiGLUContext, FP8SwiGLUConfig]], ...],
) -> FP8SwiGLUConfig:
    return select_launch_config(context, profile, target=cuda_device_caps(device), target_deltas=deltas)
