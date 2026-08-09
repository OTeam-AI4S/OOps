# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch

from oops.core import TargetDescriptor, select_target_profile
from oops.runtime.weight_gradient import DEFAULT_WEIGHT_GRADIENT_CONFIG, WeightGradientConfig

from ..schedule import PairWeightedAveragePhaseProfile, PairWeightedAverageScheduleCatalog
from . import generic as _generic
from . import sm80 as _sm80
from . import sm89 as _sm89
from . import sm90 as _sm90

SCHEDULES = PairWeightedAverageScheduleCatalog(
    weights=PairWeightedAveragePhaseProfile(
        _generic.WEIGHTS_FALLBACK,
        (*_sm80.WEIGHTS_TARGETS, *_sm89.WEIGHTS_TARGETS, *_sm90.WEIGHTS_TARGETS),
    ),
)


def dense_tile_elements(target: TargetDescriptor) -> int:
    return select_target_profile(1 << 26, target=target, profiles=_sm89.DENSE_TILE_ELEMENTS_TARGETS)


def packed_forward_tile_elements(target: TargetDescriptor) -> int:
    return min(dense_tile_elements(target), _generic.PACKED_FORWARD_TILE_ELEMENTS)


def _dense_average_layout_config(target: TargetDescriptor) -> tuple[int, int, int]:
    return select_target_profile(
        _generic.DENSE_AVERAGE_LAYOUT_CONFIG,
        target=target,
        profiles=(*_sm80.DENSE_AVERAGE_LAYOUT_TARGETS, *_sm89.DENSE_AVERAGE_LAYOUT_TARGETS),
    )


def _projection_rows(target: TargetDescriptor, dtype: torch.dtype) -> tuple[int, int, int]:
    del dtype
    return select_target_profile(
        _generic.PROJECTION_ROWS,
        target=target,
        profiles=(*_sm80.PROJECTION_ROWS_TARGETS, *_sm89.PROJECTION_ROWS_TARGETS),
    )


def _dense_projection_rows(target: TargetDescriptor, dtype: torch.dtype) -> tuple[int, int, int]:
    return select_target_profile(
        _projection_rows(target, dtype), target=target, profiles=_sm90.DENSE_PROJECTION_ROWS_TARGETS
    )


def _dense_row_alignment(target: TargetDescriptor, dtype: torch.dtype) -> int:
    if dtype not in (torch.float16, torch.bfloat16):
        return 1
    row_bytes = select_target_profile(
        dtype.itemsize, target=target, profiles=(*_sm89.DENSE_ROW_BYTES_TARGETS, *_sm90.DENSE_ROW_BYTES_TARGETS)
    )
    return row_bytes // dtype.itemsize


def _dense_weight_gradient_config(
    target: TargetDescriptor, dtype: torch.dtype, precision: str, outputs: int
) -> WeightGradientConfig:
    if dtype is torch.float32 and precision == "ieee":
        return select_target_profile(
            DEFAULT_WEIGHT_GRADIENT_CONFIG,
            target=target,
            profiles=(*_sm89.DENSE_IEEE_WEIGHT_GRADIENT_TARGETS, *_sm90.DENSE_IEEE_WEIGHT_GRADIENT_TARGETS),
        )
    narrow, wide = select_target_profile(
        (DEFAULT_WEIGHT_GRADIENT_CONFIG, DEFAULT_WEIGHT_GRADIENT_CONFIG),
        target=target,
        profiles=_sm90.DENSE_WEIGHT_GRADIENT_TARGETS,
    )
    return wide if outputs >= wide.block_m else narrow


def _dense_normalized_gradient_config(
    target: TargetDescriptor, width: int, precision: str
) -> tuple[int, int, int, int]:
    single, pipelined = select_target_profile(
        ((64, 32, 4, 1), (64, 32, 4, 1)),
        target=target,
        profiles=_sm90.DENSE_NORMALIZED_GRADIENT_TARGETS if precision == "tf32x3" else (),
    )
    return single if width <= single[1] else pipelined


def sparse_affine_block_limit(target: TargetDescriptor, block_bytes: int) -> int:
    default_workspace = _generic.SPARSE_AFFINE_WORKSPACE_BYTES
    extra_workspace = select_target_profile(
        default_workspace,
        target=target,
        profiles=(*_sm80.SPARSE_AFFINE_WORKSPACE_TARGETS, *_sm89.SPARSE_AFFINE_WORKSPACE_TARGETS),
    )
    multiprocessors = target.resources.multiprocessor_count or 0
    # Spend extra workspace only to supply a block per multiprocessor.
    return max(1, default_workspace // block_bytes, min(multiprocessors, extra_workspace // block_bytes))


__all__ = ["SCHEDULES", "dense_tile_elements", "sparse_affine_block_limit"]
