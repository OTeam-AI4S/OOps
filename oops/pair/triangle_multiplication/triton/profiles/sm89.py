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

import torch

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector
from oops.runtime import HALF_DTYPES

from ..schedule import (
    ContractionTile,
    GemmTile,
    LayerNormBackwardTile,
    SparseWitnessTile,
    TriangleContractionProblem,
    TriangleContractionRule,
    TriangleGemmProblem,
    TriangleGemmRule,
    TriangleNormProblem,
)

_SM89 = TargetSelector(backend="cuda", architectures=("sm89",))

PROJECTION_FORWARD_TARGETS = (
    TargetProfile(
        _SM89,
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
                TriangleGemmRule(
                    GemmTile(32, 32, 32, 4, 2),
                    dtypes=(torch.float32,),
                ),
            ),
        ),
    ),
)

PROJECTION_BACKWARD_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[TriangleGemmProblem, GemmTile](
            rules=(
                TriangleGemmRule(
                    GemmTile(64, 64, 32, 4, 2, share_activation=True),
                    dtypes=HALF_DTYPES,
                ),
                TriangleGemmRule(
                    GemmTile(32, 32, 32, 4, 2),
                    dtypes=(torch.float32,),
                ),
            ),
        ),
    ),
)

OUTPUT_FORWARD_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[TriangleGemmProblem, GemmTile](
            rules=(
                TriangleGemmRule(
                    GemmTile(64, 128, 32, 4, 3),
                    dtypes=HALF_DTYPES,
                    min_rows=65536,
                    min_out_channels=128,
                ),
                TriangleGemmRule(
                    GemmTile(64, 64, 32, 4, 3),
                    dtypes=HALF_DTYPES,
                ),
            ),
        ),
    ),
)

OUTPUT_BACKWARD_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[TriangleGemmProblem, GemmTile](
            rules=(
                TriangleGemmRule(
                    GemmTile(64, 64, 32, 4, 2),
                    dtypes=HALF_DTYPES,
                ),
            ),
        ),
    ),
)

GRAD_PAIR_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[TriangleGemmProblem, GemmTile](
            rules=(
                TriangleGemmRule(
                    GemmTile(128, 64, 32, 4, 3),
                    dtypes=HALF_DTYPES,
                    min_rows=65536,
                ),
            ),
        ),
    ),
)

WEIGHT_BACKWARD_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[TriangleGemmProblem, GemmTile](
            rules=(
                TriangleGemmRule(
                    GemmTile(64, 64, 64, 4, 3),
                    dtypes=HALF_DTYPES,
                    min_rows=65536,
                ),
            ),
        ),
    ),
)

CONTRACTION_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[TriangleContractionProblem, ContractionTile](
            rules=(
                TriangleContractionRule(
                    ContractionTile(64, 64, 32, 2, 8, 2),
                    dtypes=HALF_DTYPES,
                    segmented=True,
                ),
                TriangleContractionRule(
                    ContractionTile(32, 32, 32, 2, 4, 2),
                    dtypes=(torch.float32,),
                    segmented=True,
                ),
                TriangleContractionRule(
                    ContractionTile(128, 64, 32, 2, 8, 3),
                    dtypes=HALF_DTYPES,
                    segmented=False,
                    min_tokens=128,
                ),
                TriangleContractionRule(
                    ContractionTile(64, 64, 32, 2, 4, 3),
                    dtypes=HALF_DTYPES,
                    segmented=False,
                ),
                TriangleContractionRule(
                    ContractionTile(64, 32, 32, 2, 4, 2),
                    dtypes=(torch.float32,),
                    segmented=False,
                ),
            ),
        ),
    ),
)

LAYER_NORM_BACKWARD_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[TriangleNormProblem, LayerNormBackwardTile](
            default=LayerNormBackwardTile(16, 16, 2, 8, 1),
        ),
    ),
)

SPARSE_WITNESS_TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[TriangleGemmProblem, SparseWitnessTile](
            rules=(
                TriangleGemmRule(
                    SparseWitnessTile(block_channels=128, block_witnesses=32, num_warps=4),
                    min_out_channels=128,
                ),
            ),
            default=SparseWitnessTile(block_channels=64, block_witnesses=32, num_warps=4),
        ),
    ),
)
