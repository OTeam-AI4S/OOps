# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import MaskedKnnBackwardConfig, MaskedKnnProblem
from .generic import SINGLE_WARP_SELECTION

_SM80 = TargetSelector(backend="cuda", architectures=("sm80",))

_MASKED_KNN_BACKWARD_ATOMIC = LaunchProfileDelta[MaskedKnnProblem, MaskedKnnBackwardConfig](
    default=MaskedKnnBackwardConfig(block_edges=512, num_warps=4),
)

MASKED_KNN_TARGETS = (TargetProfile(_SM80, SINGLE_WARP_SELECTION),)
MASKED_KNN_BACKWARD_ATOMIC_TARGETS = (TargetProfile(_SM80, _MASKED_KNN_BACKWARD_ATOMIC),)
