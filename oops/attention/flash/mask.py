# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

MASK_NONE = 0
MASK_KEY = 1
MASK_PAIR = 2


def pair_mask_kind(query: Tensor, mask: Tensor | None) -> int:
    if mask is None:
        return MASK_NONE
    if query.dim() == 5 and mask.dim() > 5:
        return MASK_KEY if statically_known_true(mask.shape[-2] == 1) else MASK_PAIR
    if mask.dim() == query.dim() - 2:
        return MASK_KEY
    return MASK_PAIR if mask.dim() in (query.dim() - 1, query.dim()) else MASK_NONE
