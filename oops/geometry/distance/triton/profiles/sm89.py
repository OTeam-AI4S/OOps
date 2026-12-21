# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch

from oops.core import LaunchProfile, TargetProfile, TargetSelector

from ..indexed_distance_schedule import IndexedDistanceConfig, IndexedDistanceRule, IndexedDistanceSchedule

_SM89_COMPACT = IndexedDistanceConfig(
    block_edges=128,
    num_warps=4,
    coalesce="repeated",
)
_SM89_WIDE = IndexedDistanceConfig(
    block_edges=256,
    num_warps=8,
    coalesce="repeated",
)
_SM89_FORWARD_VECTORIZED = IndexedDistanceConfig(
    block_edges=512,
    num_warps=8,
    coalesce="repeated",
)
_SM89_FP64 = IndexedDistanceConfig(
    block_edges=128,
    num_warps=4,
    coalesce="uniform",
)

INDEXED_DISTANCE_TARGETS = (
    TargetProfile(
        TargetSelector(backend="cuda", architectures=("sm89",)),
        IndexedDistanceSchedule(
            LaunchProfile(
                default=_SM89_WIDE,
                rules=(
                    IndexedDistanceRule(_SM89_FP64, dtypes=(torch.float64,)),
                    IndexedDistanceRule(_SM89_COMPACT, max_total_edges=16383),
                    IndexedDistanceRule(_SM89_COMPACT, squared=True, backward=True),
                    IndexedDistanceRule(
                        _SM89_FORWARD_VECTORIZED,
                        min_total_edges=65536,
                        with_gradient=False,
                        backward=False,
                        squared=False,
                    ),
                ),
            )
        ),
    ),
)
