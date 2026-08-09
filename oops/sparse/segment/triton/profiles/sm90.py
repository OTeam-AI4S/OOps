# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import replace

from oops.core import TargetProfile, TargetSelector

from . import generic

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))

REDUCTION_TARGETS = (
    TargetProfile(
        _SM90,
        replace(
            generic.REDUCTION,
            tile_bytes=4096,
            waves=16,
            max_block_features=128,
            short_row_edges=16,
            edges_per_warp=16,
        ),
    ),
)

SOFTMAX_FRAGMENT_TARGETS = (
    TargetProfile(
        _SM90,
        replace(
            generic.SOFTMAX_FRAGMENTS,
            max_block_features=128,
            short_row_edges=16,
            edges_per_warp=8,
            feature_alignment=16,
            backward_waves=4,
            minimum_waves=16,
            wide_tile_elements=2048,
        ),
    ),
)
