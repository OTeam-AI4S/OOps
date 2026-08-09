# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from .generic import supports_segment_softmax, supports_segment_sum
from .ops import triton_segment_softmax, triton_segment_sum

__all__ = [
    "supports_segment_softmax",
    "supports_segment_sum",
    "triton_segment_softmax",
    "triton_segment_sum",
]
