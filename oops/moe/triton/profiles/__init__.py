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

import torch

from ..schedule import FP8SwiGLUConfig, FP8SwiGLUContext, RoutingLaunch, select_fp8_swiglu_config, select_routing_tile
from . import sm80 as _sm80
from . import sm89 as _sm89
from . import sm90 as _sm90
from .generic import (
    FP8_ROUTED_SWIGLU_WORKSPACE_BYTES,
    FP8_SWIGLU_PROFILE,
    FP8_WORKSPACE_ROUTES,
    MOE_ROUTING_PROFILE,
    NATIVE_ROUTED_SWIGLU_WORKSPACE_BYTES,
)

ROUTING_TARGETS = (*_sm80.ROUTING_TARGETS, *_sm89.ROUTING_TARGETS, *_sm90.ROUTING_TARGETS)
FP8_SWIGLU_TARGETS = _sm90.FP8_SWIGLU_TARGETS


def routing_launch(
    tokens: int, channels: int, top_k: int, device: torch.device, *, dtype: torch.dtype | None = None
) -> RoutingLaunch:
    return select_routing_tile(tokens, channels, top_k, device, MOE_ROUTING_PROFILE, ROUTING_TARGETS, dtype=dtype)


def fp8_swiglu_config(context: FP8SwiGLUContext, device: torch.device) -> FP8SwiGLUConfig:
    return select_fp8_swiglu_config(context, device, FP8_SWIGLU_PROFILE, FP8_SWIGLU_TARGETS)


__all__ = [
    "FP8_ROUTED_SWIGLU_WORKSPACE_BYTES",
    "FP8_WORKSPACE_ROUTES",
    "NATIVE_ROUTED_SWIGLU_WORKSPACE_BYTES",
    "fp8_swiglu_config",
    "routing_launch",
]
