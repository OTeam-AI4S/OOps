# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import LaunchProfile

from ..schedule import WeightsConfig, WeightsProblem

WEIGHTS_FALLBACK = LaunchProfile[WeightsProblem, WeightsConfig](WeightsConfig(4, 32, 1))
SPARSE_AFFINE_WORKSPACE_BYTES = 16 << 20
PACKED_FORWARD_TILE_ELEMENTS = 1 << 24
PROJECTION_ROWS = (16, 32, 8)
DENSE_AVERAGE_LAYOUT_CONFIG = (16, 128, 4)
