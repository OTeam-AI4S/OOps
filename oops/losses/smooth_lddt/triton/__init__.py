# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from .generic import supports_smooth_lddt_loss_dense
from .ops import triton_smooth_lddt_loss_dense

__all__ = [
    "supports_smooth_lddt_loss_dense",
    "triton_smooth_lddt_loss_dense",
]
