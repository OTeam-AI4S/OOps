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

from ..schedule import AttentionTile, TriangleAttentionPhase
from . import generic

_SM89 = TargetSelector(backend="cuda", architectures=("sm89",))
_TILES = {
    TriangleAttentionPhase.FORWARD: AttentionTile(64, 32, 4, 2),
    TriangleAttentionPhase.BACKWARD_QUERY: AttentionTile(64, 32, 4, 1),
    TriangleAttentionPhase.BACKWARD_KEY_VALUE: AttentionTile(32, 64, 4, 1, key_major=True),
    TriangleAttentionPhase.BACKWARD_SHARED_BIAS: AttentionTile(32, 32, 4, 2),
}
_FP32_KEY_VALUE = AttentionTile(16, 64, 4, 1, key_major=True)
_DEFAULTS = {key: _TILES.get(key[0], tile) for key, tile in generic.TABLE.defaults.items()}
for key in _DEFAULTS:
    phase, dtype, _ = key
    if phase is TriangleAttentionPhase.BACKWARD_KEY_VALUE and dtype is torch.float32:
        _DEFAULTS[key] = _FP32_KEY_VALUE
    elif key == (TriangleAttentionPhase.BACKWARD_SHARED_BIAS, torch.bfloat16, 32):
        _DEFAULTS[key] = replace(_DEFAULTS[key], num_stages=3)

_DENSE = {
    **generic.TABLE.dense,
    (TriangleAttentionPhase.BACKWARD_SHARED_BIAS, torch.bfloat16, 32): AttentionTile(64, 64, 4, 3),
}
TABLE = replace(generic.TABLE, defaults=_DEFAULTS, dense=_DENSE, compensated_kv_wide_warps=4)
TARGETS = (TargetProfile(_SM89, TABLE),)
