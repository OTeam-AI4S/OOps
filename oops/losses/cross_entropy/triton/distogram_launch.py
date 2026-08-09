# OOps
# Copyright (C) 2026-Present  Valhalla Technology

# This file is part of OOps.

# OOps is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# any later version.

# OOps is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://oops.valtech.ai/about/license-faq/>.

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
