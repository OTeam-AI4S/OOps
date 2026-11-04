# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import replace

import torch

from oops.core import LaunchProfile

from ..schedule import (
    IndexedReductionConfig,
    IndexedReductionProblem,
    IndexedReductionRule,
    IndexedReductionSchedule,
)

PORTABLE_CONFIG = IndexedReductionConfig()

INDEXED_REDUCTION_PROFILE: LaunchProfile[IndexedReductionProblem, IndexedReductionConfig] = LaunchProfile(
    default=PORTABLE_CONFIG,
    rules=(IndexedReductionRule(config=PORTABLE_CONFIG, min_features=64),),
)

INDEXED_REDUCTION_SCHEDULE = IndexedReductionSchedule(INDEXED_REDUCTION_PROFILE)

# Wide aligned rows expose enough independent columns to amortize index
# reads. For short runs, keep each feature interval in a single warp.
_WIDE = replace(PORTABLE_CONFIG, gather_tile_elements=2048)
_LOW_DEGREE = replace(_WIDE, max_block_features=512, max_block_edges=1, num_warps=1)
_TYPES = (torch.float16, torch.bfloat16, torch.float32)
WIDE_INDEXED_REDUCTION_SCHEDULE = IndexedReductionSchedule(
    LaunchProfile[IndexedReductionProblem, IndexedReductionConfig](
        default=PORTABLE_CONFIG,
        rules=(
            IndexedReductionRule(_LOW_DEGREE, min_features=512, max_average_degree=8, dtypes=_TYPES, vectorized=True),
            IndexedReductionRule(_WIDE, min_features=128, dtypes=_TYPES, vectorized=True),
        ),
    )
)
