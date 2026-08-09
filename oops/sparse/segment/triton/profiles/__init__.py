# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import TargetDescriptor, select_target_profile

from ....csr.triton.schedule import ReductionConfig
from ..softmax_fixed import SoftmaxFragmentConfig
from . import generic, sm80, sm89, sm90

REDUCTION_TARGETS = (
    *sm80.REDUCTION_TARGETS,
    *sm89.REDUCTION_TARGETS,
    *sm90.REDUCTION_TARGETS,
)

SOFTMAX_FRAGMENT_TARGETS = (
    *sm80.SOFTMAX_FRAGMENT_TARGETS,
    *sm89.SOFTMAX_FRAGMENT_TARGETS,
    *sm90.SOFTMAX_FRAGMENT_TARGETS,
)


def resolve_reduction(target: TargetDescriptor | None) -> ReductionConfig:
    return select_target_profile(generic.REDUCTION, target=target, profiles=REDUCTION_TARGETS)


def resolve_softmax_fragments(target: TargetDescriptor | None) -> SoftmaxFragmentConfig:
    return select_target_profile(generic.SOFTMAX_FRAGMENTS, target=target, profiles=SOFTMAX_FRAGMENT_TARGETS)


__all__ = [
    "REDUCTION_TARGETS",
    "SOFTMAX_FRAGMENT_TARGETS",
    "resolve_reduction",
    "resolve_softmax_fragments",
]
