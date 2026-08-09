# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import replace

import torch

from oops.core import TargetProfile, TargetSelector
from oops.runtime import HALF_DTYPES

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
    phase, dtype, width = key
    if phase is TriangleAttentionPhase.BACKWARD_KEY_VALUE and dtype is torch.float32:
        _DEFAULTS[key] = _FP32_KEY_VALUE
    elif dtype in HALF_DTYPES and width == 32:
        if phase is TriangleAttentionPhase.FORWARD:
            _DEFAULTS[key] = replace(_DEFAULTS[key], block_query=128, maxnreg=128)
        elif phase is TriangleAttentionPhase.BACKWARD_QUERY:
            _DEFAULTS[key] = replace(_DEFAULTS[key], maxnreg=128)
        elif phase is TriangleAttentionPhase.BACKWARD_SHARED_BIAS:
            _DEFAULTS[key] = AttentionTile(64, 64, 4, 3)

_RAGGED = {
    (phase, dtype, 32): tile
    for phase, tile in {
        TriangleAttentionPhase.BACKWARD_QUERY: AttentionTile(
            64, 32, 4, 3, head_alignment=32, maxnreg=128, head_major=True
        ),
        TriangleAttentionPhase.BACKWARD_KEY_VALUE: AttentionTile(
            32, 64, 4, 2, head_alignment=32, maxnreg=128, key_major=True, head_major=True
        ),
        TriangleAttentionPhase.BACKWARD_SHARED_BIAS: AttentionTile(
            64, 64, 4, 2, head_alignment=32, query_group_size=4, align_bias_gradient=True
        ),
    }.items()
    for dtype in HALF_DTYPES
}
TABLE = replace(generic.TABLE, defaults=_DEFAULTS, ragged=_RAGGED, compensated_kv_wide_warps=4)
TARGETS = (TargetProfile(_SM89, TABLE),)
