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

from dataclasses import replace

import torch

from oops.core import TargetProfile, TargetSelector

from ..schedule import AttentionTile, TileKey, TriangleAttentionPhase
from . import generic

_SM80 = TargetSelector(backend="cuda", architectures=("sm80",))

_DENSE = {
    (TriangleAttentionPhase.BACKWARD_KEY_VALUE, torch.float32, 64): AttentionTile(16, 64, 2, 3),
    (TriangleAttentionPhase.BACKWARD_KEY_VALUE, torch.float32, 128): AttentionTile(16, 64, 2, 2),
    (TriangleAttentionPhase.BACKWARD_KEY_VALUE, torch.bfloat16, 128): AttentionTile(16, 64, 2, 2, head_alignment=32),
    (TriangleAttentionPhase.BACKWARD_SHARED_BIAS, torch.float32, 32): AttentionTile(32, 64, 4, 3),
    (TriangleAttentionPhase.BACKWARD_SHARED_BIAS, torch.float32, 64): AttentionTile(32, 64, 4, 3),
    (TriangleAttentionPhase.FORWARD, torch.bfloat16, 32): AttentionTile(128, 32, 4, 3),
    (TriangleAttentionPhase.FORWARD, torch.bfloat16, 64): AttentionTile(64, 64, 4, 3),
    (TriangleAttentionPhase.BACKWARD_KEY_VALUE, torch.bfloat16, 32): AttentionTile(32, 64, 2, 2, key_major=True),
    (TriangleAttentionPhase.BACKWARD_KEY_VALUE, torch.bfloat16, 64): AttentionTile(32, 64, 4, 2, key_major=True),
    (TriangleAttentionPhase.BACKWARD_SHARED_BIAS, torch.bfloat16, 32): AttentionTile(
        128, 64, 8, 3, short_live_bias=True
    ),
    (TriangleAttentionPhase.BACKWARD_SHARED_BIAS, torch.bfloat16, 64): AttentionTile(128, 64, 8, 3),
    (TriangleAttentionPhase.FORWARD, torch.float16, 32): AttentionTile(128, 32, 4, 2),
    (TriangleAttentionPhase.FORWARD, torch.float16, 64): AttentionTile(128, 64, 4, 3),
    (TriangleAttentionPhase.BACKWARD_QUERY, torch.float16, 32): AttentionTile(128, 32, 2, 2),
    (TriangleAttentionPhase.BACKWARD_KEY_VALUE, torch.float16, 64): AttentionTile(32, 64, 4, 2, key_major=True),
    (TriangleAttentionPhase.BACKWARD_SHARED_BIAS, torch.float16, 32): AttentionTile(32, 128, 4, 3),
    (TriangleAttentionPhase.BACKWARD_SHARED_BIAS, torch.float16, 64): AttentionTile(128, 64, 8, 3),
}
_RAGGED: dict[TileKey, AttentionTile] = {
    (TriangleAttentionPhase.BACKWARD_KEY_VALUE, torch.float32, 128): AttentionTile(16, 64, 2, 2),
    (TriangleAttentionPhase.BACKWARD_KEY_VALUE, torch.bfloat16, 128): AttentionTile(16, 64, 2, 2, head_alignment=32),
    (TriangleAttentionPhase.BACKWARD_SHARED_BIAS, torch.float32, 128): AttentionTile(16, 32, 4, 2),
    (TriangleAttentionPhase.FORWARD, torch.bfloat16, 32): AttentionTile(64, 32, 2, 3, 4),
    (TriangleAttentionPhase.FORWARD, torch.bfloat16, 64): AttentionTile(64, 64, 4, 3, 2),
    (TriangleAttentionPhase.BACKWARD_QUERY, torch.bfloat16, 32): AttentionTile(128, 32, 2, 3, 8),
    (TriangleAttentionPhase.BACKWARD_QUERY, torch.bfloat16, 64): AttentionTile(32, 64, 2, 2, 4),
    (TriangleAttentionPhase.BACKWARD_KEY_VALUE, torch.bfloat16, 32): AttentionTile(32, 64, 2, 2, 4),
    (TriangleAttentionPhase.BACKWARD_KEY_VALUE, torch.bfloat16, 64): AttentionTile(32, 32, 2, 2, 4),
    (TriangleAttentionPhase.BACKWARD_SHARED_BIAS, torch.bfloat16, 32): AttentionTile(32, 64, 4, 3, 2),
    (TriangleAttentionPhase.BACKWARD_SHARED_BIAS, torch.bfloat16, 64): AttentionTile(64, 32, 4, 3, 2),
    (TriangleAttentionPhase.FORWARD, torch.float16, 32): AttentionTile(64, 32, 2, 3, 4),
    (TriangleAttentionPhase.FORWARD, torch.float16, 64): AttentionTile(64, 64, 4, 3, 4),
    (TriangleAttentionPhase.BACKWARD_QUERY, torch.float16, 32): AttentionTile(128, 32, 2, 3, 4),
    (TriangleAttentionPhase.BACKWARD_QUERY, torch.float16, 64): AttentionTile(32, 64, 2, 2, 4),
    (TriangleAttentionPhase.BACKWARD_KEY_VALUE, torch.float16, 32): AttentionTile(32, 64, 2, 3, 8),
    (TriangleAttentionPhase.BACKWARD_KEY_VALUE, torch.float16, 64): AttentionTile(32, 32, 2, 3, 4),
    (TriangleAttentionPhase.BACKWARD_SHARED_BIAS, torch.float16, 32): AttentionTile(32, 64, 4, 3, 2),
    (TriangleAttentionPhase.BACKWARD_SHARED_BIAS, torch.float16, 64): AttentionTile(32, 64, 4, 3, 2),
    (TriangleAttentionPhase.FORWARD, torch.float32, 32): AttentionTile(128, 32, 4, 3, 2),
    (TriangleAttentionPhase.FORWARD, torch.float32, 64): AttentionTile(64, 32, 4, 3, 8),
    (TriangleAttentionPhase.BACKWARD_QUERY, torch.float32, 32): AttentionTile(128, 32, 4, 1, 2),
    (TriangleAttentionPhase.BACKWARD_QUERY, torch.float32, 64): AttentionTile(32, 64, 4, 1, 4),
    (TriangleAttentionPhase.BACKWARD_KEY_VALUE, torch.float32, 32): AttentionTile(32, 32, 2, 1, 4),
    (TriangleAttentionPhase.BACKWARD_KEY_VALUE, torch.float32, 64): AttentionTile(32, 32, 4, 1, 8),
    (TriangleAttentionPhase.BACKWARD_SHARED_BIAS, torch.float32, 32): AttentionTile(64, 32, 4, 2, 2),
    (TriangleAttentionPhase.BACKWARD_SHARED_BIAS, torch.float32, 64): AttentionTile(32, 64, 4, 2, 2),
}

_TAIL = {
    (TriangleAttentionPhase.FORWARD, torch.bfloat16, 32): AttentionTile(64, 32, 4, 2, maxnreg=96),
    (TriangleAttentionPhase.BACKWARD_SHARED_BIAS, torch.bfloat16, 32): AttentionTile(64, 64, 4, 3),
}

_UNALIGNED = {
    (TriangleAttentionPhase.BACKWARD_QUERY, torch.bfloat16, 64): AttentionTile(64, 32, 4, 3),
}

TABLE = replace(
    generic.TABLE,
    dense=_DENSE,
    ragged=_RAGGED,
    unaligned=_UNALIGNED,
    tail=_TAIL,
    wide_head_maxnreg=255,
    wide_half_num_warps=8,
)

TARGETS = (TargetProfile(_SM80, TABLE),)
