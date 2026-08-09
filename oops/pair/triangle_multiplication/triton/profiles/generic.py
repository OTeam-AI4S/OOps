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

from oops.core import LaunchProfile, LaunchProfileDelta
from oops.runtime import HALF_DTYPES

from ..schedule import (
    ColumnSumTile,
    ContractionTile,
    GemmTile,
    LayerNormBackwardTile,
    LayerNormForwardTile,
    PartialReductionTile,
    SparseWitnessTile,
    TriangleContractionProblem,
    TriangleContractionRule,
    TriangleGemmProblem,
    TriangleGemmRule,
    TriangleNormProblem,
    TriangleNormRule,
)

HALF_GEMM = GemmTile(64, 64, 32, 4, 3)
FLOAT32_GEMM = GemmTile(32, 32, 32, 4, 2)

GEMM_FALLBACK = LaunchProfile[TriangleGemmProblem, GemmTile](
    HALF_GEMM,
    rules=(TriangleGemmRule(FLOAT32_GEMM, dtypes=(torch.float32,)),),
)

WIDE_GRADIENT = LaunchProfileDelta[TriangleGemmProblem, GemmTile](
    rules=(
        TriangleGemmRule(GemmTile(128, 256, 64, 8, 3), dtypes=(torch.bfloat16,), min_rows=128, min_out_channels=256),
    ),
)

GRAD_PAIR_FALLBACK = LaunchProfile[TriangleGemmProblem, GemmTile](
    HALF_GEMM,
    rules=(
        TriangleGemmRule(FLOAT32_GEMM, dtypes=(torch.float32,)),
        TriangleGemmRule(GemmTile(128, 128, 64, 4, 3), dtypes=HALF_DTYPES, min_rows=128, min_out_channels=96),
    ),
)

CONTRACTION_FALLBACK = LaunchProfile[TriangleContractionProblem, ContractionTile](
    ContractionTile(64, 64, 32, 2, 4, 3),
    rules=(TriangleContractionRule(ContractionTile(64, 64, 32, 2, 4, 2), dtypes=(torch.float32,)),),
)

LAYER_NORM_FORWARD_FALLBACK = LaunchProfile[TriangleNormProblem, LayerNormForwardTile](
    LayerNormForwardTile(max_tile_values=16384, min_rows=8, max_rows=64, num_warps=4),
)

LAYER_NORM_BACKWARD_FALLBACK = LaunchProfile[TriangleNormProblem, LayerNormBackwardTile](
    LayerNormBackwardTile(32, 32, 2, 4, 1),
    rules=(TriangleNormRule(LayerNormBackwardTile(16, 32, 2, 4, 1), dtypes=(torch.float32,)),),
)

COLUMN_SUM_FALLBACK = LaunchProfile[TriangleGemmProblem, ColumnSumTile](
    ColumnSumTile(block_rows=256, block_columns=64, max_partitions=256, num_warps=8),
)

PARTIAL_REDUCTION_FALLBACK = LaunchProfile[TriangleGemmProblem, PartialReductionTile](
    PartialReductionTile(block_columns=32, block_splits=32, num_warps=4, num_stages=1),
)

SPARSE_WITNESS_FALLBACK = LaunchProfile[TriangleGemmProblem, SparseWitnessTile](
    SparseWitnessTile(block_channels=64, block_witnesses=32, num_warps=4),
)
