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

from dataclasses import replace

import torch

from oops.core import CoreLaunchContext, CoreLaunchRule, CoreTileConfig, LaunchProfile
from oops.runtime import COMPENSATED_FLOAT32_DOTS, HALF_DTYPES

from ..schedule import SegmentedOuterProductMeanConfig, SegmentedOuterProductMeanProblem, SegmentedOuterProductMeanRule

CONTRACTION_WORKSPACE_BYTES = 512 << 20

CONTRACTION_FALLBACK = LaunchProfile[CoreLaunchContext, CoreTileConfig](
    CoreTileConfig(
        name="outer_product_mean_contraction_generic",
        block_rows=64,
        block_channels=64,
        block_reduction=32,
        num_stages=2,
    ),
    rules=(
        CoreLaunchRule(
            CoreTileConfig(
                name="outer_product_mean_contraction_half",
                block_rows=128,
                block_channels=128,
                block_reduction=32,
                num_stages=4,
            ),
            min_rows=96,
            min_channels=96,
            min_reduction=128,
            min_elements=128 * 128 * 256,
            dtypes=HALF_DTYPES,
        ),
    ),
)

DUAL_PROJECTION_FALLBACK = LaunchProfile[CoreLaunchContext, CoreTileConfig](
    CoreTileConfig(
        name="outer_product_mean_dual_projection_generic",
        block_rows=16,
        block_reduction=64,
        num_warps=1,
        num_stages=1,
    ),
    rules=(
        CoreLaunchRule(
            CoreTileConfig(
                name="outer_product_mean_dual_projection_fp32_generic",
                block_rows=16,
                block_reduction=64,
                num_warps=2,
                num_stages=1,
            ),
            dtypes=(torch.float32,),
        ),
    ),
)

TAIL_FALLBACK = LaunchProfile[CoreLaunchContext, CoreTileConfig](
    CoreTileConfig(
        name="outer_product_mean_tail_generic",
        block_rows=64,
        block_channels=64,
        block_reduction=16,
        num_warps=4,
        num_stages=1,
    )
)

BACKWARD_PAIR_FALLBACK = LaunchProfile[CoreLaunchContext, CoreTileConfig](
    CoreTileConfig(
        name="outer_product_mean_backward_pair_generic",
        block_rows=64,
        block_channels=256,
        block_reduction=16,
        num_warps=4,
        num_stages=1,
    )
)

_BOUNDED_WORKSPACE_BYTES = 256 * 1024 * 1024

SEGMENTED_OUTER_CONFIG = SegmentedOuterProductMeanConfig(
    block_rows=32,
    block_columns=32,
    block_reduction=32,
    programs_per_multiprocessor=2,
    workspace_bytes=_BOUNDED_WORKSPACE_BYTES,
    num_warps=4,
    num_stages=3,
)
SEGMENTED_COUNT_CONFIG = SegmentedOuterProductMeanConfig(
    block_rows=32,
    block_columns=32,
    block_reduction=32,
    programs_per_multiprocessor=2,
    workspace_bytes=_BOUNDED_WORKSPACE_BYTES,
    num_warps=4,
    num_stages=3,
)
SEGMENTED_PAIR_BACKWARD_CONFIG = SegmentedOuterProductMeanConfig(
    block_rows=32,
    block_columns=32,
    block_reduction=32,
    programs_per_multiprocessor=2,
    workspace_bytes=_BOUNDED_WORKSPACE_BYTES,
    num_warps=4,
    num_stages=3,
)
SEGMENTED_MASK_BACKWARD_CONFIG = SegmentedOuterProductMeanConfig(
    block_rows=32,
    block_columns=32,
    block_reduction=32,
    programs_per_multiprocessor=2,
    workspace_bytes=_BOUNDED_WORKSPACE_BYTES,
    num_warps=4,
    num_stages=3,
)

_REUSE_ACCUMULATOR_BYTES = 8 * 1024
_REUSE_STAGED_OPERAND_BYTES = 47 * 1024


def _reuse_config(config: SegmentedOuterProductMeanConfig) -> SegmentedOuterProductMeanConfig:
    accumulator_rows = _REUSE_ACCUMULATOR_BYTES // (4 * config.block_columns)
    staged_rows = (
        _REUSE_STAGED_OPERAND_BYTES // (4 * config.num_stages) - config.block_columns * config.block_reduction
    ) // config.block_reduction
    rows = min(2 * config.block_rows, accumulator_rows, staged_rows)
    return replace(config, block_rows=1 << (rows.bit_length() - 1))


def _reuse_rule(config: SegmentedOuterProductMeanConfig) -> SegmentedOuterProductMeanRule:
    return SegmentedOuterProductMeanRule(
        _reuse_config(config),
        dtypes=(torch.float32,),
        input_precisions=COMPENSATED_FLOAT32_DOTS,
        max_samples=1,
        min_hidden_channels=32,
        max_hidden_channels=64,
    )


SEGMENTED_OUTER_FALLBACK = LaunchProfile[SegmentedOuterProductMeanProblem, SegmentedOuterProductMeanConfig](
    SEGMENTED_OUTER_CONFIG,
    rules=(_reuse_rule(SEGMENTED_OUTER_CONFIG),),
)
SEGMENTED_COUNT_FALLBACK = LaunchProfile[SegmentedOuterProductMeanProblem, SegmentedOuterProductMeanConfig](
    SEGMENTED_COUNT_CONFIG,
)
SEGMENTED_PAIR_BACKWARD_FALLBACK = LaunchProfile[SegmentedOuterProductMeanProblem, SegmentedOuterProductMeanConfig](
    SEGMENTED_PAIR_BACKWARD_CONFIG,
    rules=(_reuse_rule(SEGMENTED_PAIR_BACKWARD_CONFIG),),
)
SEGMENTED_MASK_BACKWARD_FALLBACK = LaunchProfile[SegmentedOuterProductMeanProblem, SegmentedOuterProductMeanConfig](
    SEGMENTED_MASK_BACKWARD_CONFIG
)
