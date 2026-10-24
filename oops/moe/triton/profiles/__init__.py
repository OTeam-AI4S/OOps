# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch

from ..schedule import RoutingLaunch, select_routing_tile
from . import sm80 as _sm80
from . import sm89 as _sm89
from . import sm90 as _sm90
from .generic import (
    FP8_ROUTED_SWIGLU_WORKSPACE_BYTES,
    FP8_WORKSPACE_ROUTES,
    MOE_COMBINE_BACKWARD_PROFILE,
    MOE_ROUTING_PROFILE,
    NATIVE_ROUTED_SWIGLU_WORKSPACE_BYTES,
)

ROUTING_TARGETS = (*_sm80.ROUTING_TARGETS, *_sm89.ROUTING_TARGETS, *_sm90.ROUTING_TARGETS)


def routing_launch(
    tokens: int, channels: int, top_k: int, device: torch.device, *, dtype: torch.dtype | None = None
) -> RoutingLaunch:
    return select_routing_tile(tokens, channels, top_k, device, MOE_ROUTING_PROFILE, ROUTING_TARGETS, dtype=dtype)


def combine_backward_launch(
    tokens: int, channels: int, top_k: int, device: torch.device, *, dtype: torch.dtype | None = None
) -> RoutingLaunch:
    return select_routing_tile(tokens, channels, top_k, device, MOE_COMBINE_BACKWARD_PROFILE, (), dtype=dtype)


__all__ = [
    "FP8_ROUTED_SWIGLU_WORKSPACE_BYTES",
    "FP8_WORKSPACE_ROUTES",
    "NATIVE_ROUTED_SWIGLU_WORKSPACE_BYTES",
    "combine_backward_launch",
    "routing_launch",
]
