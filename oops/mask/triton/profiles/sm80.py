# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import MsaMaskConfig, MsaMaskProblem, MsaMaskRule, PairMaskConfig, PairMaskProblem, PairMaskRule

_SM80 = TargetSelector(backend="cuda", architectures=("sm80",))

MSA_MASK_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[MsaMaskProblem, MsaMaskConfig](
            default=MsaMaskConfig(block_rows=128, block_tokens=32, num_warps=4),
            rules=(
                MsaMaskRule(
                    MsaMaskConfig(block_rows=16, block_tokens=128, num_warps=4), min_rows=256, dtypes=(torch.bool,)
                ),
                MsaMaskRule(MsaMaskConfig(block_rows=32, block_tokens=64, num_warps=4), min_rows=256),
            ),
        ),
    ),
)

PAIR_MASK_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[PairMaskProblem, PairMaskConfig](
            default=PairMaskConfig(block_rows=4, block_cols=256, num_warps=1),
            rules=(PairMaskRule(PairMaskConfig(block_rows=16, block_cols=512, num_warps=4), token_multiple=16),),
        ),
    ),
)
