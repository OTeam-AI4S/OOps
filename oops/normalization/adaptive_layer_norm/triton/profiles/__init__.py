# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import TargetDescriptor, select_launch_config

from ..schedule import AdaptiveLayerNormBackwardConfig, AdaptiveLayerNormProblem, ProjectionConfig
from . import sm80, sm89, sm90
from .generic import BACKWARD_FALLBACK, FORWARD_FALLBACK

FORWARD_TARGETS = (*sm80.FORWARD_TARGETS, *sm89.FORWARD_TARGETS, *sm90.FORWARD_TARGETS)
BACKWARD_TARGETS = (*sm80.BACKWARD_TARGETS, *sm89.BACKWARD_TARGETS, *sm90.BACKWARD_TARGETS)


def select_adaptive_forward_config(problem: AdaptiveLayerNormProblem, target: TargetDescriptor) -> ProjectionConfig:
    return select_launch_config(problem, FORWARD_FALLBACK, target=target, target_deltas=FORWARD_TARGETS)


def select_adaptive_backward_config(
    problem: AdaptiveLayerNormProblem,
    target: TargetDescriptor,
) -> AdaptiveLayerNormBackwardConfig:
    return select_launch_config(problem, BACKWARD_FALLBACK, target=target, target_deltas=BACKWARD_TARGETS)


__all__ = [
    "BACKWARD_FALLBACK",
    "BACKWARD_TARGETS",
    "FORWARD_FALLBACK",
    "FORWARD_TARGETS",
    "select_adaptive_backward_config",
    "select_adaptive_forward_config",
]
