# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import TargetDescriptor, TargetSelector

from ..schedule import GateAttentionOutputScheduleCatalog, GatePhaseProfile
from . import generic as _generic
from . import sm80 as _sm80
from . import sm89 as _sm89
from . import sm90 as _sm90

_SM89_SELECTOR = TargetSelector(backend="cuda", architectures=("sm89",))

SCHEDULES = GateAttentionOutputScheduleCatalog(
    projection=GatePhaseProfile(
        _generic.PROJECTION_FALLBACK,
        (*_sm80.PROJECTION_TARGETS, *_sm89.PROJECTION_TARGETS, *_sm90.PROJECTION_TARGETS),
    ),
    linear_forward=GatePhaseProfile(
        _generic.LINEAR_FORWARD_FALLBACK,
        (*_sm80.LINEAR_TARGETS, *_sm89.LINEAR_TARGETS, *_sm90.LINEAR_TARGETS),
    ),
    backward_activation=GatePhaseProfile(
        _generic.BACKWARD_ACTIVATION_FALLBACK,
        (*_sm80.LINEAR_TARGETS, *_sm89.LINEAR_TARGETS, *_sm90.LINEAR_TARGETS),
    ),
)


def requires_tf32_rounding(target: TargetDescriptor) -> bool:
    return _SM89_SELECTOR.matches(target)


__all__ = ["SCHEDULES", "requires_tf32_rounding"]
