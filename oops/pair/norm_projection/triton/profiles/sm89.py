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
    NormProjectionProblem,
    NormProjectionRule,
    ParameterBackwardConfig,
    RowConfig,
)

_SM89 = TargetSelector(backend="cuda", architectures=("sm89",))

_FORWARD = LaunchProfileDelta[NormProjectionProblem, RowConfig](
    rules=(
        NormProjectionRule(
            RowConfig(block_rows=64, num_warps=4, num_stages=2),
            min_rows=256 * 256,
            projection_dtypes=(torch.float16, torch.bfloat16),
            max_pair_channels=128,
            max_projection_channels=32,
        ),
        NormProjectionRule(
            RowConfig(block_rows=32, num_warps=2, num_stages=2, block_pair_channels=256),
            min_rows=65536,
            projection_dtypes=(torch.float16, torch.bfloat16),
            min_pair_channels=129,
            max_pair_channels=256,
            max_projection_channels=32,
        ),
        NormProjectionRule(
            RowConfig(block_rows=16, num_warps=4, num_stages=2, block_pair_channels=256),
            min_rows=65536,
            min_pair_channels=257,
            max_pair_channels=512,
        ),
    ),
    default=RowConfig(
        block_rows=32,
        num_warps=2,
        num_stages=2,
    ),
)
FORWARD_TARGETS = (TargetProfile(_SM89, _FORWARD),)

_INPUT_BACKWARD = LaunchProfileDelta[NormProjectionProblem, RowConfig](
    rules=(
        NormProjectionRule(
            RowConfig(block_rows=16, num_warps=4, num_stages=2, block_pair_channels=512),
            projection_dtypes=(torch.float16, torch.bfloat16),
            min_pair_channels=257,
            max_pair_channels=512,
        ),
        NormProjectionRule(
            RowConfig(block_rows=16, num_warps=2, num_stages=2, block_pair_channels=256),
            min_pair_channels=129,
            max_pair_channels=256,
        ),
        NormProjectionRule(
            RowConfig(block_rows=32, num_warps=2, num_stages=2, block_pair_channels=128),
            min_rows=65536,
            projection_dtypes=(torch.float16, torch.bfloat16),
            max_pair_channels=128,
        ),
    ),
    default=RowConfig(
        block_rows=16,
        num_warps=2,
        num_stages=2,
    ),
)
INPUT_BACKWARD_TARGETS = (TargetProfile(_SM89, _INPUT_BACKWARD),)

_PARAMETER_BACKWARD = LaunchProfileDelta[NormProjectionProblem, ParameterBackwardConfig](
    rules=(
        NormProjectionRule(
            ParameterBackwardConfig(block_rows=64, block_channels=64, num_warps=8, num_stages=2),
            min_pair_channels=129,
        ),
    ),
    default=ParameterBackwardConfig(
        block_rows=64,
        block_channels=32,
        num_warps=4,
        num_stages=2,
    ),
)
PARAMETER_BACKWARD_TARGETS = (TargetProfile(_SM89, _PARAMETER_BACKWARD),)
