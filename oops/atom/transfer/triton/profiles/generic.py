# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch

from oops.core import LaunchProfile, LaunchProfileDelta
from oops.runtime import STANDARD_FLOAT_DTYPES

from ..schedule import (
    AssignmentContractConfig,
    AssignmentContractProblem,
    AssignmentContractRule,
    IndexedTransferConfig,
    IndexedTransferProblem,
    IndexedTransferRule,
)

INDEXED_TRANSFER_PROFILE = LaunchProfile[IndexedTransferProblem, IndexedTransferConfig](
    default=IndexedTransferConfig(
        block_channels=64,
        block_atoms=64,
        mask_vjp_block_atoms=16,
        gather_block_atoms=16,
        num_warps=4,
    ),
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
                block_channels=32,
                block_atoms=128,
                mask_vjp_block_atoms=16,
                gather_block_atoms=16,
                num_warps=4,
            ),
            min_atoms_per_token=65,
            unnormalized_only=True,
        ),
    ),
)

ASSIGNMENT_CONTRACT_PROFILE = LaunchProfile[AssignmentContractProblem, AssignmentContractConfig](
    default=AssignmentContractConfig(block_m=32, block_n=32, block_k=32, num_warps=4, num_stages=2),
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
)

# Wide, short atom segments fit in one warp. Gather and mask gradients benefit
# from spreading channel loads across warps.
INDEXED_TRANSFER_WIDE_DELTA = LaunchProfileDelta[IndexedTransferProblem, IndexedTransferConfig](
    rules=(
        IndexedTransferRule(
            config=IndexedTransferConfig(block_atoms=8, block_channels=128, num_warps=1),
            min_channels=128,
            dtypes=STANDARD_FLOAT_DTYPES,
            backward=False,
        ),
        IndexedTransferRule(
            config=IndexedTransferConfig(block_channels=1024, gather_block_atoms=2, num_warps=2),
            min_channels=768,
            dtypes=STANDARD_FLOAT_DTYPES,
            backward=True,
            unmasked_only=True,
        ),
        IndexedTransferRule(
            config=IndexedTransferConfig(block_channels=256, mask_vjp_block_atoms=4, gather_block_atoms=8),
            min_channels=128,
            dtypes=STANDARD_FLOAT_DTYPES,
            backward=True,
        ),
    ),
)

WIDE_HALF_CONTRACT = AssignmentContractRule(
    config=AssignmentContractConfig(block_m=128, block_n=128, block_k=64, num_warps=4, num_stages=3),
    min_m=128,
    min_n=128,
    min_k=64,
    dtypes=(torch.float16, torch.bfloat16),
)
