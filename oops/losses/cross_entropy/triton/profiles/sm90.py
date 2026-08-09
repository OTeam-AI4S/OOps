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

from oops.core import TargetDescriptor, TargetSelector
from oops.core._math import _next_power_of_two

from ..schedule import DistogramCrossEntropyPlan, DistogramCrossEntropyProblem

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))
_SECTOR_BYTES = 32
_FLOAT32_BYTES = 4


def _has_sector_sized_class_tail(problem: DistogramCrossEntropyProblem) -> bool:
    block_classes = _next_power_of_two(problem.num_classes)
    tail_classes = problem.num_classes - block_classes // 2
    return problem.dtype is torch.float32 and block_classes >= 128 and tail_classes * _FLOAT32_BYTES <= _SECTOR_BYTES


def _tune_distogram_row_plan(
    problem: DistogramCrossEntropyProblem, plan: DistogramCrossEntropyPlan, target: TargetDescriptor | None
) -> DistogramCrossEntropyPlan:
    if target is None or not _SM90.matches(target) or plan.accumulate_num_warps != 4:
        return plan
    if not _has_sector_sized_class_tail(problem):
        return plan
    resources = target.resources
    multiprocessors = resources.multiprocessor_count
    max_threads = resources.max_threads_per_multiprocessor
    warp_size = resources.warp_size
    if multiprocessors is None or max_threads is None or warp_size is None:
        return plan

    # Keep the stock row plan when the grid cannot fill its nominal thread capacity.
    stock_ctas_per_sm = max_threads // (plan.accumulate_num_warps * warp_size)
    if not stock_ctas_per_sm or plan.row_blocks * problem.batch < multiprocessors * stock_ctas_per_sm:
        return plan
    return replace(plan, accumulate_num_warps=2)
