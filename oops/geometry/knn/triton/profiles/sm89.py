# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import MaskedKnnBackwardConfig, MaskedKnnConfig, MaskedKnnProblem, MaskedKnnRule

_SM89 = TargetSelector(backend="cuda", architectures=("sm89",))

_MASKED_KNN_FORWARD = LaunchProfileDelta[MaskedKnnProblem, MaskedKnnConfig](
    rules=(
        MaskedKnnRule(
            config=MaskedKnnConfig(block_key=256, num_warps=4),
            min_topk=64,
            max_topk=128,
            dtypes=(torch.float32, torch.bfloat16, torch.float16),
            min_points_per_sample=128,
        ),
    )
)

_MASKED_KNN_BACKWARD_ATOMIC = LaunchProfileDelta[MaskedKnnProblem, MaskedKnnBackwardConfig]()
_MASKED_KNN_BACKWARD_DETERMINISTIC = LaunchProfileDelta[MaskedKnnProblem, MaskedKnnBackwardConfig]()

MASKED_KNN_TARGETS = (TargetProfile(_SM89, _MASKED_KNN_FORWARD),)
MASKED_KNN_BACKWARD_ATOMIC_TARGETS = (TargetProfile(_SM89, _MASKED_KNN_BACKWARD_ATOMIC),)
MASKED_KNN_BACKWARD_DETERMINISTIC_TARGETS = (TargetProfile(_SM89, _MASKED_KNN_BACKWARD_DETERMINISTIC),)
