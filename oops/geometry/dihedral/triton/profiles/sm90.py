# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch

from oops.core import LaunchProfile, TargetProfile, TargetSelector

from ..schedule import IndexedSignedDihedralConfig, IndexedSignedDihedralRule, IndexedSignedDihedralSchedule

_SM90_WIDE = IndexedSignedDihedralConfig(
    block_edges=256,
    num_warps=8,
    coalesce="repeated",
)
_SM90_COMPACT = IndexedSignedDihedralConfig(
    block_edges=128,
    num_warps=4,
    coalesce="repeated",
)
_SM90_FP64 = IndexedSignedDihedralConfig(
    block_edges=128,
    num_warps=4,
    coalesce="uniform",
)

INDEXED_SIGNED_DIHEDRAL_TARGETS = (
    TargetProfile(
        TargetSelector(backend="cuda", architectures=("sm90",)),
        IndexedSignedDihedralSchedule(
            LaunchProfile(
                default=_SM90_WIDE,
                rules=(
                    IndexedSignedDihedralRule(_SM90_FP64, dtypes=(torch.float64,)),
                    IndexedSignedDihedralRule(_SM90_COMPACT, max_total_edges=33791),
                    IndexedSignedDihedralRule(_SM90_COMPACT, with_gradient=True),
                    IndexedSignedDihedralRule(_SM90_COMPACT, second_order=True),
                ),
            )
        ),
    ),
)
