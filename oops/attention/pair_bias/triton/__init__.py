# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from .generic import supports_segmented_pair_bias_attention
from .ops import (
    supports_pair_bias_attention,
    triton_pair_bias_attention,
    triton_segmented_pair_bias_attention,
)

__all__ = [
    "supports_pair_bias_attention",
    "supports_segmented_pair_bias_attention",
    "triton_pair_bias_attention",
    "triton_segmented_pair_bias_attention",
]
