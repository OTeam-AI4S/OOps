# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
from torch import Tensor

from oops.core import CoreLaunchContext, TargetDescriptor, select_core_tile
from oops.runtime import cuda_device_caps, shared_memory_budget

from . import kernel, sm89, sm90
from .profiles import DUAL_PROJECTION_FALLBACK, DUAL_PROJECTION_TARGETS
from .profiles.sm89 import PACKED_DUAL_PROJECTION_CONFIG
from .schedule import (
    DualProjectionPlan,
    DualProjectionProblem,
    PairBackwardPlan,
    SegmentedOuterProductMeanPlan,
    SegmentedOuterProductMeanProblem,
    _make_dual_projection_plan,
)


def _dual_projection_plan(
    problem: DualProjectionProblem,
    device: torch.device,
    *,
    packed: bool = False,
) -> DualProjectionPlan | None:
    target = cuda_device_caps(device)
    packed_sm89 = packed and sm89._supports_target(target)
    effective_channels = max(problem.channels, 1)
    config = (
        PACKED_DUAL_PROJECTION_CONFIG
        if packed_sm89
        else select_core_tile(
            CoreLaunchContext(
                num_rows=problem.rows,
                channels=problem.hidden,
                reduction=effective_channels,
                dtype=problem.dtype,
            ),
            DUAL_PROJECTION_FALLBACK,
            target=target,
            target_deltas=DUAL_PROJECTION_TARGETS,
        )
    )
    return _make_dual_projection_plan(problem, config, shared_memory_budget(target), flat_grid=packed_sm89)


def _launch_pair_backward(
    target: TargetDescriptor | None,
    plan: PairBackwardPlan,
    input_precision: str,
    *operands,
    count_stride: int,
) -> None:
    ada_panel = target is not None and sm89._supports_target(target)
    kernel._project_outer_mean_backward_pair[plan.grid](
        *operands,
        plan.block_rows,
        plan.block_hidden,
        plan.block_channels,
        plan.row_aligned,
        plan.flat_grid,
        input_precision=input_precision,
        ada_panel=ada_panel,
        count_stride=count_stride,
        num_warps=plan.num_warps,
        num_stages=plan.num_stages,
        enable_reflect_ftz=not ada_panel,
    )


def _launch_segmented_outer(
    operation,
    left: Tensor,
    right: Tensor,
    problem: SegmentedOuterProductMeanProblem,
    plan: SegmentedOuterProductMeanPlan,
    depth: int,
    *args,
) -> None:
    target = cuda_device_caps(left.device)
    if sm90._supports_target(target):
        sm90._launch_segmented_outer(operation, left, right, problem, plan, target, depth, *args)
        return
    config = plan.config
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
        USE_TMA=False,
        num_warps=config.num_warps,
        num_stages=config.num_stages,
    )
