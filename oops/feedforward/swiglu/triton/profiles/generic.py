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

from dataclasses import replace

import torch

from oops.core import LaunchProfile
from oops.feedforward.triton import DenseFFNConfig, DenseFFNProblem, DenseFFNRule
from oops.runtime import HALF_DTYPES

_FP32_SMALL = DenseFFNConfig(block_m=32, block_n=32, block_k=32, num_warps=4, num_stages=2)
_FP32_WIDE = DenseFFNConfig(block_m=64, block_n=64, block_k=32, num_warps=4, num_stages=2)

_HALF_DEFAULT = DenseFFNConfig(block_m=64, block_n=64, block_k=32, num_warps=4, num_stages=2)
_HALF_GATE_UP_SMALL = DenseFFNConfig(block_m=64, block_n=32, block_k=64, num_warps=4, num_stages=2)
_HALF_GATE_UP_BWD = DenseFFNConfig(block_m=64, block_n=32, block_k=32, num_warps=4, num_stages=2)
_HALF_GEMM = replace(_HALF_DEFAULT, num_stages=3)

PROFILE = LaunchProfile[DenseFFNProblem, DenseFFNConfig](
    _FP32_SMALL,
    rules=(
        DenseFFNRule(
            _HALF_GATE_UP_BWD,
            phases=("gate_up_backward",),
            dtypes=HALF_DTYPES,
        ),
        DenseFFNRule(
            _HALF_DEFAULT,
            phases=("gate_up_forward",),
            dtypes=HALF_DTYPES,
            min_rows=64,
            min_outputs=64,
        ),
        DenseFFNRule(
            _HALF_GATE_UP_SMALL,
            phases=("gate_up_forward",),
            dtypes=HALF_DTYPES,
        ),
        DenseFFNRule(
            _HALF_GEMM,
            phases=("gemm", "weight_gradient"),
            dtypes=HALF_DTYPES,
        ),
        DenseFFNRule(
            _FP32_WIDE,
            dtypes=(torch.float32,),
            min_rows=64,
            min_outputs=64,
        ),
    ),
)
