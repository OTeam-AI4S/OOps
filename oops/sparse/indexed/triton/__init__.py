# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from .generic import _run_gather as gather_indexed
from .generic import reduce_indexed_products
from .ops import triton_indexed_reduce

__all__ = ["gather_indexed", "reduce_indexed_products", "triton_indexed_reduce"]
