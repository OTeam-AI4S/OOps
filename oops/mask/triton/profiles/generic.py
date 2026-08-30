# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import LaunchProfile

from ..schedule import MsaMaskConfig, MsaMaskProblem, PairMaskConfig, PairMaskProblem

MSA_MASK_PROFILE = LaunchProfile[MsaMaskProblem, MsaMaskConfig](
    default=MsaMaskConfig(block_rows=64, block_tokens=32, num_warps=4),
)

PAIR_MASK_PROFILE = LaunchProfile[PairMaskProblem, PairMaskConfig](
    default=PairMaskConfig(block_rows=8, block_cols=128, num_warps=4),
)
