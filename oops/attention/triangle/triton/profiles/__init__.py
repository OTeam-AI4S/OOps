# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import TargetDescriptor

from ..schedule import TileTable, _select_tile_table
from . import generic as _generic
from . import sm80 as _sm80
from . import sm89 as _sm89
from . import sm90 as _sm90

TARGETS = (*_sm80.TARGETS, *_sm89.TARGETS, *_sm90.TARGETS)


def tile_table(target: TargetDescriptor | None) -> TileTable:
    return _select_tile_table(_generic.TABLE, TARGETS, target)


__all__ = ["TARGETS", "tile_table"]
