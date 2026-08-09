# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from math import isqrt

import torch

from oops.core import TargetDescriptor, TargetSelector
from oops.core.math import ceil_div
from oops.runtime import CUDA_MAX_GRID_X, CUDA_MAX_GRID_YZ, HALF_DTYPES

from .schedule import PROFILED_HEAD_TILE, AttentionTile

_HOPPER = TargetSelector(backend="cuda", architectures=("sm90",))


def _fuse_value_accumulator(target: TargetDescriptor, dtype: torch.dtype, block_channel: int) -> bool:
    return _HOPPER.matches(target) and dtype in HALF_DTYPES and block_channel == PROFILED_HEAD_TILE


def _square_tiles(cells: int, matrices: int, width: int, height: int = 1) -> int:
    # Bound the sum of rounded tile counts without reading device lengths.
    # For square samples, sum(n) <= sqrt(matrices * sum(n**2)).
    matrices = min(matrices, cells)
    rows = isqrt(matrices * cells)
    return (cells + (width + height - 2) * rows + matrices * (width - 1) * (height - 1)) // (width * height)


def _row_tiles(groups: int, cols: int, cells: int, samples: int, block: int) -> int:
    if cols:
        return samples * groups * ceil_div(cols, block)
    return _square_tiles(cells, samples, block)


def _sample_grid(
    target: TargetDescriptor, tile: AttentionTile, tiles: int, samples: int, *, uniform: bool
) -> tuple[int, int]:
    programs = ceil_div(tiles, samples)
    if not uniform:
        # Each sample has its own grid-stride loop. Reserve enough programs
        # for one wave on the largest sample when lengths are very uneven.
        wave = (target.resources.multiprocessor_count or 1) * tile.programs_per_multiprocessor
        programs = max(programs, min(wave, tiles))
    return min(programs, CUDA_MAX_GRID_X), min(samples, CUDA_MAX_GRID_YZ)
