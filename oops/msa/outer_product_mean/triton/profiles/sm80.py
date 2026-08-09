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

from oops.core import (
    CoreLaunchContext,
    CoreLaunchRule,
    CoreTileConfig,
    LaunchProfileDelta,
    TargetProfile,
    TargetSelector,
)
from oops.runtime import HALF_DTYPES

from ..schedule import SegmentedOuterProductMeanConfig, SegmentedOuterProductMeanProblem, SegmentedOuterProductMeanRule
from . import generic

_SM80 = TargetSelector(backend="cuda", architectures=("sm80",))

_DUAL_PROJECTION_BF16 = replace(
    generic.DUAL_PROJECTION_FALLBACK.default,
    name="outer_product_mean_dual_projection_bfloat16",
    block_rows=64,
    num_warps=4,
)
_DUAL_PROJECTION_RESIDENT_BF16 = replace(_DUAL_PROJECTION_BF16, block_reduction=128)
DUAL_PROJECTION_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[CoreLaunchContext, CoreTileConfig](
            rules=(
                CoreLaunchRule(config=_DUAL_PROJECTION_RESIDENT_BF16, dtypes=(torch.bfloat16,), max_reduction=128),
                CoreLaunchRule(config=_DUAL_PROJECTION_BF16, dtypes=(torch.bfloat16,)),
            )
        ),
    ),
)
DENSE_FORWARD_WORKSPACE_TARGETS = (TargetProfile(_SM80, 256 << 20),)

_TAIL_HALF = replace(
    generic.TAIL_FALLBACK.default,
    name="outer_product_mean_tail_half",
    block_channels=128,
    block_reduction=64,
    num_stages=4,
)
TAIL_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[CoreLaunchContext, CoreTileConfig](
            rules=(CoreLaunchRule(config=_TAIL_HALF, dtypes=HALF_DTYPES),)
        ),
    ),
)

_BACKWARD_PAIR_HALF = replace(
    generic.BACKWARD_PAIR_FALLBACK.default,
    name="outer_product_mean_backward_pair_half",
    block_reduction=32,
    num_stages=3,
)
BACKWARD_PAIR_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[CoreLaunchContext, CoreTileConfig](
            rules=(CoreLaunchRule(config=_BACKWARD_PAIR_HALF, dtypes=HALF_DTYPES),)
        ),
    ),
)


def _grouped(config: SegmentedOuterProductMeanConfig) -> SegmentedOuterProductMeanRule:
    return SegmentedOuterProductMeanRule(
        replace(config, block_rows=64, block_columns=64, block_reduction=32, programs_per_multiprocessor=2),
        dtypes=(torch.bfloat16,),
        max_hidden_channels=16,
    )


_BF16_OUTER_WIDE = SegmentedOuterProductMeanRule(
    replace(
        generic.SEGMENTED_OUTER_CONFIG,
        block_rows=128,
        block_columns=128,
        block_reduction=32,
        programs_per_multiprocessor=2,
        num_warps=4,
        num_stages=4,
    ),
    dtypes=(torch.bfloat16,),
    min_hidden_channels=32,
)
_BF16_PAIR_WIDE = SegmentedOuterProductMeanRule(
    replace(
        generic.SEGMENTED_PAIR_BACKWARD_CONFIG,
        block_rows=64,
        block_columns=128,
        block_reduction=128,
        programs_per_multiprocessor=2,
        num_warps=8,
    ),
    dtypes=(torch.bfloat16,),
    min_hidden_channels=32,
)
_BF16_MASK = SegmentedOuterProductMeanRule(
    replace(generic.SEGMENTED_MASK_BACKWARD_CONFIG, programs_per_multiprocessor=4),
    dtypes=(torch.bfloat16,),
)


def _targets(*rules: SegmentedOuterProductMeanRule):
    return (
        TargetProfile(
            _SM80,
            LaunchProfileDelta[SegmentedOuterProductMeanProblem, SegmentedOuterProductMeanConfig](rules=rules),
        ),
    )


def _large_float32(config: SegmentedOuterProductMeanConfig) -> SegmentedOuterProductMeanRule:
    return SegmentedOuterProductMeanRule(
        replace(config, block_rows=64),
        dtypes=(torch.float32,),
        min_hidden_channels=32,
        max_hidden_channels=32,
        min_pair_cells=65536,
    )


SEGMENTED_COUNT_TARGETS = _targets(_large_float32(generic.SEGMENTED_COUNT_CONFIG))
SEGMENTED_MASK_BACKWARD_TARGETS = _targets(_large_float32(generic.SEGMENTED_MASK_BACKWARD_CONFIG), _BF16_MASK)
SEGMENTED_OUTER_TARGETS = _targets(
    _large_float32(generic.SEGMENTED_OUTER_CONFIG), _BF16_OUTER_WIDE, _grouped(generic.SEGMENTED_OUTER_CONFIG)
)
SEGMENTED_PAIR_BACKWARD_TARGETS = _targets(
    _large_float32(generic.SEGMENTED_PAIR_BACKWARD_CONFIG),
    _BF16_PAIR_WIDE,
    _grouped(generic.SEGMENTED_PAIR_BACKWARD_CONFIG),
)
