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

from collections.abc import Callable
from contextvars import copy_context

import torch
import triton
from torch import Tensor

from oops.core import TargetDescriptor, TargetSelector
from oops.runtime import HALF_DTYPES, INT32_MAX

from .schedule import SegmentedOuterProductMeanPlan, SegmentedOuterProductMeanProblem

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))


def _supports_target(target: TargetDescriptor) -> bool:
    return _SM90.matches(target)


def _can_use_outer_tma(left: Tensor, right: Tensor, problem: SegmentedOuterProductMeanProblem) -> bool:
    row_bytes = problem.hidden_channels * left.element_size()
    return (
        left.dtype in HALF_DTYPES
        and row_bytes > 0
        and row_bytes % 16 == 0
        and left.data_ptr() % 16 == 0
        and right.data_ptr() % 16 == 0
        and left.numel() <= INT32_MAX
    )


def _launch_with_allocator(launch: Callable[[], None], device: torch.device) -> None:
    def launch_tma() -> None:
        triton.set_allocator(lambda size, alignment, stream: torch.empty(size, dtype=torch.uint8, device=device))
        launch()

    # Preserve the caller's Triton allocator on this host thread.
    copy_context().run(launch_tma)


def _launch_segmented_outer(
    operation,
    left: Tensor,
    right: Tensor,
    problem: SegmentedOuterProductMeanProblem,
    plan: SegmentedOuterProductMeanPlan,
    *args,
) -> None:
    config = plan.config
    use_tma = _can_use_outer_tma(left, right, problem)

    def launch() -> None:
        operation[plan.grid](
            left,
            right,
            *args,
            problem.hidden_channels,
            plan.grid[0],
            config.block_rows,
            config.block_columns,
            config.block_reduction,
            input_precision=plan.input_precision,
            pipeline_stages=config.num_stages,
            USE_TMA=use_tma,
            num_warps=config.num_warps,
            num_stages=config.num_stages,
        )

    if use_tma:
        _launch_with_allocator(launch, left.device)
    else:
        launch()
