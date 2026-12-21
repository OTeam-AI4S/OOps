# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch

from oops.core import LaunchProfile, TargetProfile, TargetSelector

from ..indexed_distance_schedule import IndexedDistanceConfig, IndexedDistanceRule, IndexedDistanceSchedule

_SM90_COMPACT = IndexedDistanceConfig(
    block_edges=128,
    num_warps=4,
    coalesce="repeated",
)
_SM90_WIDE = IndexedDistanceConfig(
    block_edges=256,
    num_warps=8,
    coalesce="repeated",
)
_SM90_FP64 = IndexedDistanceConfig(
    block_edges=128,
    num_warps=4,
    coalesce="uniform",
)

INDEXED_DISTANCE_TARGETS = (
    TargetProfile(
        TargetSelector(backend="cuda", architectures=("sm90",)),
        IndexedDistanceSchedule(
            LaunchProfile(
                default=_SM90_WIDE,
                rules=(
                    IndexedDistanceRule(_SM90_FP64, dtypes=(torch.float64,)),
                    IndexedDistanceRule(_SM90_COMPACT, max_total_edges=33791),
                    IndexedDistanceRule(_SM90_COMPACT, squared=True, backward=True),
                ),
            )
        ),
    ),
)
