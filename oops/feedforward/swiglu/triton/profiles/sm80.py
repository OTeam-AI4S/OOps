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
from oops.feedforward.triton import DenseFFNConfig, DenseFFNProblem, DenseFFNRule
from oops.runtime import HALF_DTYPES

_SM80 = TargetSelector(backend="cuda", architectures=("sm80",))

_SM80_GATE_UP_UNALIGNED_WIDE = DenseFFNConfig(block_m=128, block_n=128, block_k=32, num_warps=8, num_stages=2)
_SM80_GATE_UP_UNALIGNED = DenseFFNConfig(block_m=128, block_n=64, block_k=32, num_warps=4, num_stages=3)
_SM80_GATE_UP = DenseFFNConfig(block_m=128, block_n=32, block_k=32, num_warps=4, num_stages=3)
_SM80_GEMM_WIDE = DenseFFNConfig(block_m=128, block_n=128, block_k=32, num_warps=8, num_stages=3)
_SM80_WEIGHT_WIDE = DenseFFNConfig(block_m=64, block_n=128, block_k=64, num_warps=8, num_stages=3)
_SM80_FP32_WIDE = DenseFFNConfig(block_m=64, block_n=64, block_k=32, num_warps=4, num_stages=3)

TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[DenseFFNProblem, DenseFFNConfig](
            rules=(
                DenseFFNRule(
                    _SM80_GATE_UP_UNALIGNED_WIDE,
                    phases=("gate_up_forward",),
                    dtypes=HALF_DTYPES,
                    min_tiles=216,
                    require_unaligned=True,
                ),
                DenseFFNRule(
                    _SM80_GATE_UP_UNALIGNED,
                    phases=("gate_up_forward",),
                    dtypes=HALF_DTYPES,
                    min_rows=64,
                    require_unaligned=True,
                ),
                DenseFFNRule(
                    _SM80_GATE_UP,
                    phases=("gate_up_forward", "gate_up_backward"),
                    dtypes=HALF_DTYPES,
                    min_rows=64,
                ),
                DenseFFNRule(
                    _SM80_GEMM_WIDE,
                    phases=("gemm",),
                    dtypes=HALF_DTYPES,
                    min_rows=128,
                    min_outputs=128,
                ),
                DenseFFNRule(
                    _SM80_WEIGHT_WIDE,
                    phases=("weight_gradient",),
                    dtypes=HALF_DTYPES,
                    min_outputs=64,
                    min_inputs=128,
                ),
                DenseFFNRule(
                    _SM80_FP32_WIDE,
                    dtypes=(torch.float32,),
                    min_rows=64,
                    min_outputs=64,
                ),
            ),
        ),
    ),
)
