# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import replace

import torch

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
        (_FORWARD, 32): AttentionTile(128, 32, 4, 3, head_alignment=32, maxnreg=128, head_major=True),
        (_QUERY, 32): AttentionTile(128, 32, 4, 3, head_alignment=32, maxnreg=128, head_major=True),
        (_KEY_VALUE, 32): AttentionTile(32, 128, 4, 3, head_alignment=32, key_major=True, head_major=True),
        (_SHARED_BIAS, 32): AttentionTile(64, 64, 4, 3, head_alignment=32),
        (_FORWARD, 64): AttentionTile(64, 64, 4, 3, head_alignment=16),
        (_QUERY, 64): AttentionTile(64, 64, 4, 3, head_alignment=16),
        (_KEY_VALUE, 64): AttentionTile(64, 64, 4, 2, head_alignment=16, key_major=True),
        (_FORWARD, 128): AttentionTile(128, 64, 4, 2, head_alignment=32),
        (_SHARED_BIAS, 128): AttentionTile(64, 32, 4, 2, head_alignment=32),
    }.items()
    for dtype in HALF_DTYPES
}

_SHARED_DENSE = {
    (_QUERY, torch.bfloat16, 16): replace(_DENSE[(_QUERY, torch.bfloat16, 32)], head_alignment=16),
}
for dtype in HALF_DTYPES:
    _SHARED_DENSE[(_KEY_VALUE, dtype, 32)] = replace(_DENSE[(_KEY_VALUE, dtype, 32)], transpose_bias=True)
    _SHARED_DENSE[(_SHARED_BIAS, dtype, 32)] = replace(
        _DENSE[(_SHARED_BIAS, dtype, 32)], group_stages=4, query_group_size=4
    )
for width in (16, 64):
    _SHARED_DENSE[(_SHARED_BIAS, torch.bfloat16, width)] = AttentionTile(
        64, 64, 4, 3, head_alignment=width, group_stages=4, query_group_size=4
    )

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
for dtype in HALF_DTYPES:
    for phase in (_FORWARD, _QUERY, _KEY_VALUE):
        _RAGGED[(phase, dtype, 32)] = _DENSE[(phase, dtype, 32)]
        _RAGGED[(phase, dtype, 128)] = replace(_DEFAULTS[(phase, dtype, 128)], programs_per_multiprocessor=4)
    _RAGGED[(_SHARED_BIAS, dtype, 32)] = replace(
        _SHARED_DENSE[(_SHARED_BIAS, dtype, 32)],
        align_bias_gradient=True,
        group_stages=3,
        programs_per_multiprocessor=2,
    )

TABLE = replace(generic.TABLE, defaults=_DEFAULTS, dense=_DENSE, shared_dense=_SHARED_DENSE, ragged=_RAGGED)
TARGETS = (TargetProfile(_SM90, TABLE),)
