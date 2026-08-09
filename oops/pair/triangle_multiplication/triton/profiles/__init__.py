# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from ..schedule import TrianglePhaseProfile, TriangleScheduleCatalog
from . import generic as _generic
from . import sm80 as _sm80
from . import sm89 as _sm89
from . import sm90 as _sm90

SCHEDULES = TriangleScheduleCatalog(
    projection_forward=TrianglePhaseProfile(
        _generic.GEMM_FALLBACK,
        (*_sm80.PROJECTION_FORWARD_TARGETS, *_sm89.PROJECTION_TARGETS, *_sm90.PROJECTION_TARGETS),
    ),
    projection_backward=TrianglePhaseProfile(
        _generic.GEMM_FALLBACK,
        (*_sm80.PROJECTION_BACKWARD_TARGETS, *_sm89.PROJECTION_TARGETS, *_sm90.PROJECTION_TARGETS),
    ),
    output_forward=TrianglePhaseProfile(
        _generic.GEMM_FALLBACK,
        (*_sm80.OUTPUT_FORWARD_TARGETS, *_sm89.OUTPUT_TARGETS, *_sm90.OUTPUT_TARGETS),
    ),
    output_backward=TrianglePhaseProfile(
        _generic.GEMM_FALLBACK,
        (*_sm80.OUTPUT_BACKWARD_TARGETS, *_sm89.OUTPUT_TARGETS, *_sm90.OUTPUT_TARGETS),
    ),
    grad_pair=TrianglePhaseProfile(
        _generic.GRAD_PAIR_FALLBACK,
        (*_sm80.GRADIENT_TARGETS, *_sm89.GRAD_PAIR_TARGETS, *_sm90.GRADIENT_TARGETS),
    ),
    weight_backward=TrianglePhaseProfile(
        _generic.GRAD_PAIR_FALLBACK,
        (*_sm80.WEIGHT_BACKWARD_TARGETS, *_sm89.WEIGHT_BACKWARD_TARGETS, *_sm90.GRADIENT_TARGETS),
    ),
    contraction_forward=TrianglePhaseProfile(
        _generic.CONTRACTION_FALLBACK,
        (*_sm80.CONTRACTION_TARGETS, *_sm89.CONTRACTION_TARGETS, *_sm90.CONTRACTION_TARGETS),
    ),
    contraction_backward=TrianglePhaseProfile(
        _generic.CONTRACTION_FALLBACK,
        (*_sm80.CONTRACTION_TARGETS, *_sm89.CONTRACTION_TARGETS, *_sm90.CONTRACTION_TARGETS),
    ),
    layer_norm_forward=TrianglePhaseProfile(
        _generic.LAYER_NORM_FORWARD_FALLBACK,
        (*_sm80.LAYER_NORM_FORWARD_TARGETS, *_sm90.LAYER_NORM_FORWARD_TARGETS),
    ),
    layer_norm_backward=TrianglePhaseProfile(
        _generic.LAYER_NORM_BACKWARD_FALLBACK,
        (*_sm80.LAYER_NORM_BACKWARD_TARGETS, *_sm89.LAYER_NORM_BACKWARD_TARGETS, *_sm90.LAYER_NORM_BACKWARD_TARGETS),
    ),
    column_sum=TrianglePhaseProfile(_generic.COLUMN_SUM_FALLBACK),
    partial_reduction=TrianglePhaseProfile(_generic.PARTIAL_REDUCTION_FALLBACK),
    sparse_witness=TrianglePhaseProfile(
        _generic.SPARSE_WITNESS_FALLBACK,
        (*_sm80.SPARSE_WITNESS_TARGETS, *_sm89.SPARSE_WITNESS_TARGETS, *_sm90.SPARSE_WITNESS_TARGETS),
    ),
)

__all__ = ["SCHEDULES"]
