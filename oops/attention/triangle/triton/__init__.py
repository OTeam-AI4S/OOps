# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from .generic import (
    supports_triangle_attention,
)
from .ops import (
    triton_triangle_attention,
    uniform_sample_table,
)

__all__ = [
    "supports_triangle_attention",
    "triton_triangle_attention",
    "uniform_sample_table",
]
