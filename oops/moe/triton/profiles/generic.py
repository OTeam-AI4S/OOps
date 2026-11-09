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

from dataclasses import replace

from oops.core import CoreLaunchContext, CoreLaunchRule, CoreTileConfig, LaunchProfile

from ..schedule import FP8SwiGLUConfig, FP8SwiGLUContext, FP8SwiGLURule

NATIVE_ROUTED_SWIGLU_WORKSPACE_BYTES = 1 << 30
FP8_ROUTED_SWIGLU_WORKSPACE_BYTES = 1 << 30
FP8_WORKSPACE_ROUTES = 262144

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

_FP8_DEFAULT = FP8SwiGLUConfig(
    amax_rows=32,
    amax_max_columns=1024,
    amax_warps=8,
    pack_rows=32,
    pack_columns=64,
    pack_warps=4,
    down_output_block=128,
    down_input_block=128,
)

FP8_SWIGLU_PROFILE = LaunchProfile[FP8SwiGLUContext, FP8SwiGLUConfig](
    _FP8_DEFAULT,
    rules=(
        FP8SwiGLURule(
            replace(_FP8_DEFAULT, down_output_block=64),
            max_outputs=64,
        ),
    ),
)
