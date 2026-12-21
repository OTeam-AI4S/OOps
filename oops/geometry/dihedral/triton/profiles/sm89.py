# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch

from oops.core import LaunchProfile, TargetProfile, TargetSelector

from ..schedule import IndexedSignedDihedralConfig, IndexedSignedDihedralRule, IndexedSignedDihedralSchedule

_SM89_COMPACT = IndexedSignedDihedralConfig(
    block_edges=128,
    num_warps=4,
    coalesce="repeated",
)
_SM89_WIDE = IndexedSignedDihedralConfig(
    block_edges=256,
    num_warps=8,
    coalesce="repeated",
)
_SM89_FORWARD_VECTORIZED = IndexedSignedDihedralConfig(
    block_edges=512,
    num_warps=8,
    coalesce="repeated",
)
_SM89_FP64 = IndexedSignedDihedralConfig(
    block_edges=128,
    num_warps=4,
    coalesce="uniform",
)

INDEXED_SIGNED_DIHEDRAL_TARGETS = (
    TargetProfile(
        TargetSelector(backend="cuda", architectures=("sm89",)),
        IndexedSignedDihedralSchedule(
            LaunchProfile(
                default=_SM89_WIDE,
                rules=(
                    IndexedSignedDihedralRule(_SM89_FP64, dtypes=(torch.float64,)),
                    IndexedSignedDihedralRule(_SM89_COMPACT, max_total_edges=16383),
                    IndexedSignedDihedralRule(_SM89_COMPACT, second_order=True),
                    IndexedSignedDihedralRule(_SM89_COMPACT, min_total_edges=65536, with_gradient=True),
                    IndexedSignedDihedralRule(
                        _SM89_FORWARD_VECTORIZED,
                        min_total_edges=65536,
                        with_gradient=False,
                        backward=False,
                    ),
                ),
            )
        ),
    ),
)
