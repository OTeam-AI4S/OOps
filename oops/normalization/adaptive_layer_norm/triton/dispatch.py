# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from torch import Tensor
from triton.tools.tensor_descriptor import TensorDescriptor

from oops.core import TargetDescriptor
from oops.runtime import HALF_DTYPES, cuda_device_caps, shared_memory_budget
from oops.runtime.cuda import can_map_tma_matrix

from . import source_owned
from .profiles import select_adaptive_forward_config
from .profiles.sm90 import SM90
from .schedule import AdaptiveLayerNormProblem, ProjectionPlan


def _resolve_adaptive_forward(target: TargetDescriptor, problem: AdaptiveLayerNormProblem) -> ProjectionPlan:
    config = select_adaptive_forward_config(problem, target)
    return source_owned._forward_plan(problem, config, shared_memory_budget(target))


def _projection_tiles(
    left: Tensor, right: Tensor, left_block: list[int], right_block: list[int]
) -> tuple[Tensor | TensorDescriptor, Tensor | TensorDescriptor, bool]:
    if (
        left.dtype in HALF_DTYPES
        and SM90.matches(cuda_device_caps(left.device))
        and can_map_tma_matrix(left)
        and can_map_tma_matrix(right)
    ):
        return TensorDescriptor.from_tensor(left, left_block), TensorDescriptor.from_tensor(right, right_block), True
    return left, right, False
