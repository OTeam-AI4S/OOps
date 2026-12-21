# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch

from oops.core import LaunchProfile, TargetProfile, TargetSelector

from ..schedule import IndexedSignedDihedralConfig, IndexedSignedDihedralRule, IndexedSignedDihedralSchedule

_SM80_WIDE = IndexedSignedDihedralConfig(
    block_edges=256,
    num_warps=8,
    coalesce="repeated",
)
_SM80_COMPACT = IndexedSignedDihedralConfig(
    block_edges=128,
    num_warps=4,
    coalesce="repeated",
)
_SM80_FP64 = IndexedSignedDihedralConfig(
    block_edges=128,
    num_warps=4,
    coalesce="uniform",
)

INDEXED_SIGNED_DIHEDRAL_TARGETS = (
    TargetProfile(
        TargetSelector(backend="cuda", architectures=("sm80",)),
        IndexedSignedDihedralSchedule(
            LaunchProfile(
                default=_SM80_WIDE,
                rules=(
                    IndexedSignedDihedralRule(_SM80_FP64, dtypes=(torch.float64,)),
                    IndexedSignedDihedralRule(_SM80_COMPACT, max_total_edges=27647),
                    IndexedSignedDihedralRule(_SM80_COMPACT, with_gradient=True),
                    IndexedSignedDihedralRule(_SM80_COMPACT, second_order=True),
                ),
            )
        ),
    ),
)
