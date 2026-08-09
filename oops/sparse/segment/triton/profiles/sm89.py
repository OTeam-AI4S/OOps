# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import replace

from oops.core import TargetProfile, TargetSelector

from . import generic

_SM89 = TargetSelector(backend="cuda", architectures=("sm89",))

REDUCTION_TARGETS = (TargetProfile(_SM89, replace(generic.REDUCTION, tile_bytes=2048, waves=2)),)

SOFTMAX_FRAGMENT_TARGETS = (
    TargetProfile(_SM89, replace(generic.SOFTMAX_FRAGMENTS, min_block_features=32, backward_waves=2)),
)
