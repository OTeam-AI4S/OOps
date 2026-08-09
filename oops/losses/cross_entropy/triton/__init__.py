# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from .generic import supports_cross_entropy
from .ops import triton_cross_entropy

__all__ = [
    "supports_cross_entropy",
    "triton_cross_entropy",
]
