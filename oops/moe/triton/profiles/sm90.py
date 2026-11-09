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

from oops.core import (
    CoreLaunchContext,
    CoreLaunchRule,
    CoreTileConfig,
    LaunchProfileDelta,
    TargetProfile,
    TargetSelector,
)

from ..schedule import FP8SwiGLUConfig, FP8SwiGLUContext, FP8SwiGLURule
from .generic import _FP8_DEFAULT, MOE_ROUTING_WIDE

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))

ROUTING_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[CoreLaunchContext, CoreTileConfig](
            rules=(CoreLaunchRule(MOE_ROUTING_WIDE, min_rows=32, min_channels=256),),
        ),
    ),
)

FP8_SWIGLU_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[FP8SwiGLUContext, FP8SwiGLUConfig](
            rules=(
                FP8SwiGLURule(
                    replace(
                        _FP8_DEFAULT, amax_rows=64, amax_max_columns=64, amax_warps=4, pack_columns=128, pack_warps=8
                    ),
                    min_hidden=65,
                    max_hidden=256,
                    hidden_alignment=64,
                    backward=True,
                    same_128_span=True,
                ),
                FP8SwiGLURule(
                    replace(_FP8_DEFAULT, amax_rows=64, amax_max_columns=64, amax_warps=4),
                    min_hidden=65,
                    max_hidden=256,
                    hidden_alignment=64,
                    backward=True,
                ),
                FP8SwiGLURule(
                    replace(_FP8_DEFAULT, amax_max_columns=64, amax_warps=4, pack_rows=64, pack_warps=8),
                    min_hidden=65,
                    max_hidden=256,
                    hidden_alignment=64,
                    backward=False,
                    columnwise_only=True,
                ),
                FP8SwiGLURule(
                    replace(_FP8_DEFAULT, amax_max_columns=64, amax_warps=4),
                    min_hidden=65,
                    max_hidden=256,
                    hidden_alignment=64,
                    backward=False,
                ),
                FP8SwiGLURule(
                    replace(_FP8_DEFAULT, pack_columns=128, pack_warps=8),
                    backward=True,
                    same_128_span=True,
                ),
            ),
        ),
    ),
)
