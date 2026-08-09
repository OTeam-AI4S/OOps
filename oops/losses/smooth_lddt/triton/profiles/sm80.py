# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import (
    SmoothLddtDenseConfig,
    SmoothLddtDenseProblem,
    SmoothLddtDenseRule,
    SmoothLddtDenseSchedule,
    SmoothLddtMaskConfig,
    SmoothLddtMaskProblem,
    SmoothLddtMaskRule,
    SmoothLddtMaskSchedule,
)

_SM80 = TargetSelector(backend="cuda", architectures=("sm80",))
DENSE_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[SmoothLddtDenseProblem, SmoothLddtDenseSchedule](
            rules=(
                SmoothLddtDenseRule(
                    SmoothLddtDenseSchedule(SmoothLddtDenseConfig(block_pairs=256)),
                    min_atoms=512,
                    dtypes=(torch.float32, torch.bfloat16),
                ),
            )
        ),
    ),
)
MASK_FORWARD_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[SmoothLddtMaskProblem, SmoothLddtMaskSchedule](
            rules=(
                SmoothLddtMaskRule(
                    SmoothLddtMaskSchedule(SmoothLddtMaskConfig(block_pairs=512, num_warps=1)),
                    min_atoms=1024,
                    dtypes=(torch.float32, torch.bfloat16),
                ),
            )
        ),
    ),
)
