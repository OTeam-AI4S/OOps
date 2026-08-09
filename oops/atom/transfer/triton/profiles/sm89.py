# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import (
    AssignmentContractConfig,
    AssignmentContractProblem,
    AssignmentContractRule,
    IndexedTransferConfig,
    IndexedTransferProblem,
    IndexedTransferRule,
)

_SM89 = TargetSelector(backend="cuda", architectures=("sm89",))

INDEXED_TRANSFER_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[IndexedTransferProblem, IndexedTransferConfig](
            rules=(
                IndexedTransferRule(
                    config=IndexedTransferConfig(
                        block_channels=32,
                        block_atoms=32,
                        mask_vjp_block_atoms=16,
                        gather_block_atoms=8,
                        num_warps=4,
                    ),
                    dtypes=(torch.float64,),
                ),
                IndexedTransferRule(
                    config=IndexedTransferConfig(
                        block_channels=64,
                        block_atoms=64,
                        mask_vjp_block_atoms=16,
                        gather_block_atoms=16,
                        num_warps=4,
                    ),
                    min_channels=64,
                ),
            ),
        ),
    ),
)

ASSIGNMENT_CONTRACT_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[AssignmentContractProblem, AssignmentContractConfig](
            rules=(
                AssignmentContractRule(
                    config=AssignmentContractConfig(block_m=32, block_n=32, block_k=8, num_warps=8, num_stages=2),
                    dtypes=(torch.float64,),
                ),
                AssignmentContractRule(
                    config=AssignmentContractConfig(block_m=64, block_n=64, block_k=32, num_warps=8, num_stages=3),
                    min_m=64,
                    min_n=64,
                ),
            ),
        ),
    ),
)
