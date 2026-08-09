# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from ..schedule import (
    FactorizedLinearPhaseProfile,
    FactorizedLinearScheduleCatalog,
    SegmentedFactorizedLinearPhaseProfile,
    SegmentedFactorizedLinearScheduleCatalog,
)
from . import generic as _generic
from . import sm80 as _sm80
from . import sm89 as _sm89
from . import sm90 as _sm90

SCHEDULES = FactorizedLinearScheduleCatalog(
    pair_projection=FactorizedLinearPhaseProfile(
        _generic.PAIR_PROJECTION_FALLBACK,
        (*_sm80.PAIR_PROJECTION_TARGETS, *_sm89.PAIR_PROJECTION_TARGETS, *_sm90.PAIR_PROJECTION_TARGETS),
    ),
    token_projection=FactorizedLinearPhaseProfile(_generic.TOKEN_PROJECTION_FALLBACK, _sm89.TOKEN_PROJECTION_TARGETS),
    token_reduction=FactorizedLinearPhaseProfile(_generic.TOKEN_REDUCTION_FALLBACK, _sm89.TOKEN_REDUCTION_TARGETS),
    backward_gemm=FactorizedLinearPhaseProfile(
        _generic.BACKWARD_GEMM_FALLBACK,
        (*_sm80.BACKWARD_GEMM_TARGETS, *_sm89.BACKWARD_GEMM_TARGETS, *_sm90.BACKWARD_GEMM_TARGETS),
    ),
    weight_backward=FactorizedLinearPhaseProfile(
        _generic.WEIGHT_BACKWARD_FALLBACK,
        (*_sm80.WEIGHT_BACKWARD_TARGETS, *_sm89.WEIGHT_BACKWARD_TARGETS, *_sm90.WEIGHT_BACKWARD_TARGETS),
    ),
    bias_reduction=FactorizedLinearPhaseProfile(_generic.BIAS_REDUCTION_FALLBACK),
    partial_reduction=FactorizedLinearPhaseProfile(_generic.PARTIAL_REDUCTION_FALLBACK),
)
SEGMENTED_SCHEDULES = SegmentedFactorizedLinearScheduleCatalog(
    token_projection=SegmentedFactorizedLinearPhaseProfile(
        _generic.SEGMENTED_TOKEN_PROJECTION_FALLBACK,
        _sm89.SEGMENTED_TOKEN_PROJECTION_TARGETS,
    ),
    pair_projection=SegmentedFactorizedLinearPhaseProfile(
        _generic.SEGMENTED_PAIR_PROJECTION_FALLBACK,
        (
            *_sm80.SEGMENTED_PAIR_PROJECTION_TARGETS,
            *_sm89.SEGMENTED_PAIR_PROJECTION_TARGETS,
            *_sm90.SEGMENTED_PAIR_PROJECTION_TARGETS,
        ),
    ),
    token_reduction=SegmentedFactorizedLinearPhaseProfile(
        _generic.SEGMENTED_TOKEN_REDUCTION_FALLBACK,
        (
            *_sm80.SEGMENTED_TOKEN_REDUCTION_TARGETS,
            *_sm89.SEGMENTED_TOKEN_REDUCTION_TARGETS,
        ),
    ),
)

__all__ = ["SCHEDULES", "SEGMENTED_SCHEDULES"]
