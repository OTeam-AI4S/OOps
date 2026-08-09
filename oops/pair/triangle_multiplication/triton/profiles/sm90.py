# OOps
# Copyright (C) 2026-Present  Valhalla Technology

# This file is part of OOps.

# OOps is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# any later version.

# OOps is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://oops.valtech.ai/about/license-faq/>.

from __future__ import annotations

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector
from oops.runtime import HALF_DTYPES

from ..schedule import (
    ContractionTile,
    GemmTile,
    LayerNormBackwardTile,
    LayerNormForwardTile,
    TriangleContractionProblem,
    TriangleContractionRule,
    TriangleGemmProblem,
    TriangleGemmRule,
    TriangleNormProblem,
    TriangleNormRule,
)
from .generic import WIDE_GRADIENT

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))

GRADIENT_TARGETS = (TargetProfile(_SM90, WIDE_GRADIENT),)

PROJECTION_FORWARD_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[TriangleGemmProblem, GemmTile](
            rules=(
                TriangleGemmRule(
                    GemmTile(128, 64, 32, 4, 3, share_activation=True),
                    dtypes=HALF_DTYPES,
                    min_rows=65536,
                    min_out_channels=64,
                ),
                TriangleGemmRule(
                    GemmTile(64, 64, 32, 4, 3, share_activation=True),
                    dtypes=HALF_DTYPES,
                ),
            ),
        ),
    ),
)

PROJECTION_BACKWARD_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[TriangleGemmProblem, GemmTile](
            rules=(
                TriangleGemmRule(
                    GemmTile(128, 64, 64, 4, 3, share_activation=True),
                    dtypes=HALF_DTYPES,
                    min_out_channels=256,
                ),
                TriangleGemmRule(
                    GemmTile(64, 64, 32, 4, 3, share_activation=True),
                    dtypes=HALF_DTYPES,
                ),
            ),
        ),
    ),
)

OUTPUT_FORWARD_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[TriangleGemmProblem, GemmTile](
            rules=(
                TriangleGemmRule(
                    GemmTile(128, 64, 64, 4, 3),
                    dtypes=HALF_DTYPES,
                    min_rows=128,
                    min_out_channels=96,
                ),
            ),
        ),
    ),
)

OUTPUT_BACKWARD_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[TriangleGemmProblem, GemmTile](
            rules=(
                TriangleGemmRule(
                    GemmTile(64, 128, 64, 4, 3),
                    dtypes=HALF_DTYPES,
                    min_rows=128,
                    min_out_channels=96,
                ),
            ),
        ),
    ),
)

CONTRACTION_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[TriangleContractionProblem, ContractionTile](
            rules=(
                TriangleContractionRule(
                    ContractionTile(128, 256, 64, 2, 8, 3),
                    dtypes=HALF_DTYPES,
                    segmented=False,
                    min_tokens=128,
                ),
            ),
        ),
    ),
)

LAYER_NORM_FORWARD_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[TriangleNormProblem, LayerNormForwardTile](
            rules=(
                TriangleNormRule(
                    LayerNormForwardTile(max_tile_values=16384, min_rows=8, max_rows=32, num_warps=4),
                    dtypes=HALF_DTYPES,
                    unaligned_position_bytes=16,
                ),
            ),
        ),
    ),
)

LAYER_NORM_BACKWARD_TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[TriangleNormProblem, LayerNormBackwardTile](
            rules=(
                TriangleNormRule(
                    LayerNormBackwardTile(32, 32, 2, 8, 2),
                    dtypes=HALF_DTYPES,
                    min_hidden_width=512,
                ),
            ),
        ),
    ),
)
