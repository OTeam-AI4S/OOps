# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import AssignmentContractConfig, AssignmentContractProblem, AssignmentContractRule
from .generic import INDEXED_TRANSFER_WIDE_DELTA, WIDE_HALF_CONTRACT

_SM80 = TargetSelector(backend="cuda", architectures=("sm80",))

INDEXED_TRANSFER_TARGETS = (TargetProfile(_SM80, INDEXED_TRANSFER_WIDE_DELTA),)

ASSIGNMENT_CONTRACT_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[AssignmentContractProblem, AssignmentContractConfig](
            rules=(
                WIDE_HALF_CONTRACT,
                AssignmentContractRule(
                    config=AssignmentContractConfig(block_m=64, block_n=128, block_k=16, num_warps=4, num_stages=3),
                    min_m=64,
                    min_n=128,
                    min_k=512,
                    dtypes=(torch.float32,),
                ),
                AssignmentContractRule(
                    config=AssignmentContractConfig(block_m=64, block_n=32, block_k=16, num_warps=4, num_stages=3),
                    min_m=64,
                    min_n=32,
                    min_k=16,
                    dtypes=(torch.float32,),
                ),
            ),
        ),
    ),
)
