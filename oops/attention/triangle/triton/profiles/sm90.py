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

from oops.core import TargetProfile, TargetSelector
from oops.runtime import HALF_DTYPES

from ..schedule import AttentionTile, TileKey, TriangleAttentionPhase
from . import generic

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))
_FORWARD = TriangleAttentionPhase.FORWARD
_QUERY = TriangleAttentionPhase.BACKWARD_QUERY
_KEY_VALUE = TriangleAttentionPhase.BACKWARD_KEY_VALUE
_SHARED_BIAS = TriangleAttentionPhase.BACKWARD_SHARED_BIAS

_DEFAULTS = dict(generic.TABLE.defaults)
for dtype in HALF_DTYPES:
    _DEFAULTS[(_SHARED_BIAS, dtype, 128)] = AttentionTile(32, 32, 2, 2)
    _DEFAULTS[(_SHARED_BIAS, dtype, 256)] = AttentionTile(32, 64, 4, 2)

_DENSE = {
    (phase, dtype, width): tile
    for (phase, width), tile in {
        (_FORWARD, 64): AttentionTile(64, 64, 4, 3, head_alignment=16),
        (_QUERY, 64): AttentionTile(64, 64, 4, 3, head_alignment=16),
        (_KEY_VALUE, 64): AttentionTile(64, 64, 4, 2, head_alignment=16, key_major=True),
        (_FORWARD, 128): AttentionTile(128, 64, 4, 2, head_alignment=32),
        (_SHARED_BIAS, 128): AttentionTile(64, 32, 4, 2, head_alignment=32),
    }.items()
    for dtype in HALF_DTYPES
}

_RAGGED: dict[TileKey, AttentionTile] = {
    (phase, dtype, width): tile
    for (phase, width), tile in {
        (_FORWARD, 64): AttentionTile(64, 64, 4, 3, 2),
        (_QUERY, 64): AttentionTile(32, 64, 2, 2, 4),
        (_KEY_VALUE, 64): AttentionTile(32, 32, 2, 2, 4, key_major=True),
        (_SHARED_BIAS, 64): AttentionTile(32, 64, 4, 3, 2),
        (_SHARED_BIAS, 128): AttentionTile(32, 32, 2, 2, 4),
    }.items()
    for dtype in HALF_DTYPES
}
for phase in (_FORWARD, _QUERY, _KEY_VALUE):
    for dtype in HALF_DTYPES:
        _RAGGED[(phase, dtype, 128)] = replace(_DEFAULTS[(phase, dtype, 128)], programs_per_multiprocessor=4)

TABLE = replace(generic.TABLE, defaults=_DEFAULTS, dense=_DENSE, ragged=_RAGGED)
TARGETS = (TargetProfile(_SM90, TABLE),)
