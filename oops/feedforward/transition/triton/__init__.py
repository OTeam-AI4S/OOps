# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from .generic import (
    prepare_transition_operands,
    resolve_transition_precisions,
)
from .ops import triton_transition

__all__ = [
    "prepare_transition_operands",
    "resolve_transition_precisions",
    "triton_transition",
]
