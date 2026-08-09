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
    CrossEntropyConfig,
    CrossEntropyProblem,
    CrossEntropyRule,
    CrossEntropySchedule,
    DistogramCrossEntropyConfig,
    DistogramCrossEntropyProblem,
    DistogramCrossEntropyRule,
    DistogramCrossEntropySchedule,
)

_SM89 = TargetSelector(backend="cuda", architectures=("sm89",))

CROSS_ENTROPY_FORWARD_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[CrossEntropyProblem, CrossEntropySchedule](
            rules=(
                CrossEntropyRule(
                    CrossEntropySchedule(CrossEntropyConfig(block_rows=64)),
                    min_rows=1 << 18,
                    min_classes=64,
                    max_classes=128,
                    dtypes=(torch.float16, torch.bfloat16),
                ),
            )
        ),
    ),
)

CROSS_ENTROPY_BACKWARD_TARGETS: tuple[
    TargetProfile[LaunchProfileDelta[CrossEntropyProblem, CrossEntropySchedule]], ...
] = ()

DISTOGRAM_FORWARD_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[DistogramCrossEntropyProblem, DistogramCrossEntropySchedule](
            rules=(
                DistogramCrossEntropyRule(
                    DistogramCrossEntropySchedule(
                        DistogramCrossEntropyConfig(block_rows=128, max_block_elements=8192, accumulate_num_warps=4)
                    ),
                    min_tokens=128,
                    min_classes=32,
                    max_classes=128,
                ),
            )
        ),
    ),
)

DISTOGRAM_BACKWARD_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[DistogramCrossEntropyProblem, DistogramCrossEntropySchedule](
            rules=(
                DistogramCrossEntropyRule(
                    DistogramCrossEntropySchedule(
                        DistogramCrossEntropyConfig(block_rows=64, max_block_elements=8192, accumulate_num_warps=4)
                    ),
                    min_tokens=128,
                    min_classes=64,
                    max_classes=128,
                    dtypes=(torch.float16, torch.bfloat16),
                ),
            )
        ),
    ),
)
