# OOps
# Copyright (C) 2026-Present  Valhalla Technology

# This file is part of OOps.

# OOps is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# any later version.

# OOps is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://oops.valtech.ai/about/license-faq/>.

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
