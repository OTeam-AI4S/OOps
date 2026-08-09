# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from ..schedule import NormProjectionPhaseProfile, NormProjectionScheduleCatalog
from . import generic as _generic
from . import sm80 as _sm80
from . import sm89 as _sm89
from . import sm90 as _sm90

SCHEDULES = NormProjectionScheduleCatalog(
    forward=NormProjectionPhaseProfile(
        _generic.ROW_FALLBACK,
        (*_sm80.FORWARD_TARGETS, *_sm89.FORWARD_TARGETS, *_sm90.FORWARD_TARGETS),
    ),
    input_backward=NormProjectionPhaseProfile(
        _generic.ROW_FALLBACK,
        (*_sm80.INPUT_BACKWARD_TARGETS, *_sm89.INPUT_BACKWARD_TARGETS, *_sm90.INPUT_BACKWARD_TARGETS),
    ),
    parameter_backward=NormProjectionPhaseProfile(
        _generic.PARAMETER_BACKWARD_FALLBACK,
        (
            *_sm80.PARAMETER_BACKWARD_TARGETS,
            *_sm89.PARAMETER_BACKWARD_TARGETS,
            *_sm90.PARAMETER_BACKWARD_TARGETS,
        ),
    ),
    parameter_reduction=NormProjectionPhaseProfile(_generic.PARAMETER_REDUCTION_FALLBACK),
)

__all__ = ["SCHEDULES"]
