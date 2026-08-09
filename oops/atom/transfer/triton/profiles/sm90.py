# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import AssignmentContractConfig, AssignmentContractProblem, AssignmentContractRule
from .generic import INDEXED_TRANSFER_WIDE_DELTA, WIDE_HALF_CONTRACT

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))

INDEXED_TRANSFER_TARGETS = (TargetProfile(_SM90, INDEXED_TRANSFER_WIDE_DELTA),)

ASSIGNMENT_CONTRACT_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[AssignmentContractProblem, AssignmentContractConfig](
            rules=(
                WIDE_HALF_CONTRACT,
                AssignmentContractRule(
                    config=AssignmentContractConfig(block_m=128, block_n=64, block_k=32, num_warps=4, num_stages=4),
                    min_m=512,
                    min_n=512,
                    min_k=512,
                    dtypes=(torch.float32,),
                    padded_rows_only=True,
                ),
                AssignmentContractRule(
                    config=AssignmentContractConfig(block_m=32, block_n=64, block_k=16, num_warps=4, num_stages=3),
                    min_m=32,
                    min_n=64,
                    min_k=16,
                    dtypes=(torch.float32,),
                ),
            ),
        ),
    ),
)
