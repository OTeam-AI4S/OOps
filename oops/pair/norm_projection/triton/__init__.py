# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from .generic import (
    norm_projection_backward,
    norm_projection_forward,
    prepare_eager_norm_projection,
    require_norm_projection_precision,
    resolve_norm_projection_precision,
    supports_norm_projection,
    supports_prepared_norm_projection,
)
from .ops import (
    triton_norm_projection,
)

__all__ = [
    "norm_projection_backward",
    "norm_projection_forward",
    "prepare_eager_norm_projection",
    "require_norm_projection_precision",
    "resolve_norm_projection_precision",
    "supports_norm_projection",
    "supports_prepared_norm_projection",
    "triton_norm_projection",
]
