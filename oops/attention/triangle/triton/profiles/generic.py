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

import torch

from oops.runtime import HALF_DTYPES

from ..schedule import (
    AttentionTile,
    TileKey,
    TileTable,
    TriangleAttentionPhase,
)

_DTYPES = (*HALF_DTYPES, torch.float32)
_WIDTHS = (16, 32, 64, 128, 256)


def _staged(tile: AttentionTile, block_channel: int, phase: TriangleAttentionPhase) -> AttentionTile:
    stages = 3 if block_channel <= 64 else 2 if block_channel <= 128 else 1
    warps = max(tile.num_warps, 4) if phase is TriangleAttentionPhase.BACKWARD_KEY_VALUE else tile.num_warps
    return AttentionTile(tile.block_query, tile.block_key, warps, stages, key_major=tile.key_major)


_TILES = {
    TriangleAttentionPhase.FORWARD: AttentionTile(128, 32, 4, 3),
    TriangleAttentionPhase.BACKWARD_QUERY: AttentionTile(128, 32, 4, 3),
    TriangleAttentionPhase.BACKWARD_KEY_VALUE: AttentionTile(32, 64, 2, 3, key_major=True),
    TriangleAttentionPhase.BACKWARD_SHARED_BIAS: AttentionTile(32, 32, 4, 3),
}

_DEFAULTS: dict[TileKey, AttentionTile] = {
    (phase, dtype, width): _staged(tile, width, phase)
    for phase, tile in _TILES.items()
    for dtype in _DTYPES
    for width in _WIDTHS
}

TABLE = TileTable(defaults=_DEFAULTS)
