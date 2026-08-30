# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import MsaMaskConfig, MsaMaskProblem, PairMaskConfig, PairMaskProblem

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))

MSA_MASK_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[MsaMaskProblem, MsaMaskConfig](
            default=MsaMaskConfig(block_rows=128, block_tokens=32, num_warps=4),
        ),
    ),
)

PAIR_MASK_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[PairMaskProblem, PairMaskConfig](
            default=PairMaskConfig(block_rows=8, block_cols=128, num_warps=4),
        ),
    ),
)
