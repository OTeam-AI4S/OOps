# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import triton
import triton.language as tl

from oops.core.triton import feature_tile_id
from oops.runtime.cuda import CUDA_MAX_GRID_X, MAX_FEATURE_TILES, feature_grid, launch_program_tiles


def _launch_distogram_tiles(entry, rows: int, batches: int, *operands, **config) -> None:
    if rows <= CUDA_MAX_GRID_X and batches <= MAX_FEATURE_TILES:
        grid = feature_grid(rows, batches)
        entry.run(*operands, split_batch=grid[2] > 1, grid=grid, warmup=False, **config)
        return
    # Only the final page can include padding in the batch axes.
    for start in range(0, batches, MAX_FEATURE_TILES):
        _, y, z = feature_grid(min(rows, CUDA_MAX_GRID_X), min(batches - start, MAX_FEATURE_TILES))
        launch_program_tiles(
            entry,
            rows,
            *operands,
            grid_tail=(y, z),
            split_batch=z > 1,
            batch_start=start,
            **config,
        )


@triton.jit
def _distogram_batch_tile(split_batch: tl.constexpr, batch_start):
    batch = feature_tile_id() if split_batch else tl.program_id(1)
    if batch_start is not None:
        batch = batch.to(tl.int64) + tl.cast(batch_start, tl.int64)
    return batch
