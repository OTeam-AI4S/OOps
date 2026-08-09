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

from oops.attention.flash.triton import (
    AttentionLaunchContext,
    AttentionLaunchRule,
    AttentionStagePolicy,
    AttentionStageRule,
    AttentionTileConfig,
)
from oops.attention.flash.triton.schedule import (
    SegmentedAttentionConfig,
    SegmentedAttentionProblem,
    SegmentedAttentionRule,
)
from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector
from oops.runtime import HALF_DTYPES

from . import generic

_SM89 = TargetSelector(backend="cuda", architectures=("sm89",))
_ALL_DTYPES = (*HALF_DTYPES, torch.float32)
_STAGES_2_2_1 = AttentionStagePolicy(rules=(AttentionStageRule(128, 2),), fallback=1)
_STAGES_2_1 = AttentionStagePolicy(rules=(AttentionStageRule(32, 2),), fallback=1)
_STAGES_1 = AttentionStagePolicy(rules=(), fallback=1)


def _delta(*rules: AttentionLaunchRule) -> tuple[TargetProfile, ...]:
    return (TargetProfile(_SM89, LaunchProfileDelta[AttentionLaunchContext, AttentionTileConfig](rules=rules)),)


def _seg_delta(*rules: SegmentedAttentionRule) -> tuple[TargetProfile, ...]:
    return (TargetProfile(_SM89, LaunchProfileDelta[SegmentedAttentionProblem, SegmentedAttentionConfig](rules=rules)),)


FORWARD_TARGETS = _delta(
    AttentionLaunchRule(
        replace(generic.FORWARD_FALLBACK.default, name="pair_bias_forward_sm89_half", stage_policy=_STAGES_2_2_1),
        element_sizes=(2,),
    ),
    AttentionLaunchRule(
        replace(
            generic.FORWARD_FALLBACK.default,
            name="pair_bias_forward_sm89_fp32",
            stage_policy=_STAGES_2_1,
            query_budget_bytes=8192,
        ),
        element_sizes=(4,),
    ),
)
PREPROCESS_TARGETS: tuple[TargetProfile, ...] = ()
QUERY_TARGETS = _delta(
    AttentionLaunchRule(
        replace(
            generic.QUERY_FALLBACK.default,
            name="pair_bias_backward_query_sm89",
            block_query=64,
            block_key=32,
            num_warps=4,
            stage_policy=_STAGES_2_1,
            query_budget_bytes=8192,
        ),
        element_sizes=(2, 4),
    ),
)
QUERY_TF32X3_TARGETS = _delta(
    AttentionLaunchRule(
        replace(
            generic.QUERY_TF32X3_FALLBACK.default,
            name="pair_bias_backward_query_tf32x3_sm89",
            block_query=64,
            block_key=32,
            num_warps=4,
            stage_policy=_STAGES_1,
            query_budget_bytes=8192,
        ),
        element_sizes=(4,),
    ),
)
KEY_VALUE_TARGETS = _delta(
    AttentionLaunchRule(
        replace(
            generic.KEY_VALUE_FALLBACK.default,
            name="pair_bias_backward_key_value_sm89",
            block_query=32,
            block_key=64,
            num_warps=4,
            stage_policy=_STAGES_1,
            query_budget_bytes=8192,
            key_budget_bytes=8192,
        ),
        element_sizes=(2, 4),
    ),
)
KEY_VALUE_TF32X3_TARGETS = _delta(
    AttentionLaunchRule(
        replace(
            generic.KEY_VALUE_TF32X3_FALLBACK.default,
            name="pair_bias_backward_key_value_tf32x3_sm89",
            block_query=32,
            block_key=32,
            num_warps=4,
            stage_policy=_STAGES_1,
            query_budget_bytes=8192,
            key_budget_bytes=8192,
        ),
        element_sizes=(4,),
    ),
)
GRAD_BIAS_TARGETS = _delta(
    AttentionLaunchRule(
        replace(
            generic.GRAD_BIAS_FALLBACK.default,
            name="pair_bias_grad_bias_sm89_small",
            block_query=16,
            block_key=32,
        ),
        max_query_length=256,
        max_block_channel=32,
        element_sizes=(2,),
    ),
    AttentionLaunchRule(
        replace(
            generic.GRAD_BIAS_FALLBACK.default,
            name="pair_bias_grad_bias_sm89_fp32",
            block_query=16,
            block_key=64,
        ),
        min_block_channel=64,
        max_block_channel=64,
        element_sizes=(4,),
    ),
)
WIDE_TF32X3_MAXNREG: tuple[TargetProfile[int | None], ...] = ()
STREAMED_TOKEN_STEPS: tuple[TargetProfile[int | None], ...] = ()

SEGMENTED_FORWARD_TARGETS = _seg_delta(
    SegmentedAttentionRule(
        SegmentedAttentionConfig(
            replace(
                generic.SEGMENTED_FORWARD_FALLBACK.default.tile,
                name="pair_bias_segmented_forward_sm89_half",
                stage_policy=_STAGES_2_2_1,
            ),
            2,
        ),
        HALF_DTYPES,
    ),
    SegmentedAttentionRule(
        SegmentedAttentionConfig(
            replace(
                generic.SEGMENTED_FORWARD_FALLBACK.default.tile,
                name="pair_bias_segmented_forward_sm89_fp32",
                stage_policy=_STAGES_2_1,
                query_budget_bytes=8192,
            ),
            2,
        ),
        (torch.float32,),
    ),
)
SEGMENTED_PREPROCESS_TARGETS: tuple[TargetProfile, ...] = ()
SEGMENTED_QUERY_TARGETS = _seg_delta(
    SegmentedAttentionRule(
        SegmentedAttentionConfig(
            replace(
                generic.SEGMENTED_QUERY_FALLBACK.default.tile,
                name="pair_bias_segmented_backward_query_sm89",
                block_query=64,
                block_key=32,
                num_warps=4,
                stage_policy=_STAGES_2_1,
                query_budget_bytes=8192,
            ),
            2,
        ),
        _ALL_DTYPES,
    ),
)
SEGMENTED_KEY_VALUE_TARGETS = _seg_delta(
    SegmentedAttentionRule(
        SegmentedAttentionConfig(
            replace(
                generic.SEGMENTED_KEY_VALUE_FALLBACK.default.tile,
                name="pair_bias_segmented_backward_key_value_sm89",
                block_query=32,
                block_key=64,
                num_warps=4,
                stage_policy=_STAGES_1,
                query_budget_bytes=8192,
                key_budget_bytes=8192,
            ),
            2,
        ),
        _ALL_DTYPES,
    ),
)
SEGMENTED_KEY_VALUE_TF32X3_TARGETS = _seg_delta(
    SegmentedAttentionRule(
        SegmentedAttentionConfig(
            replace(
                generic.SEGMENTED_KEY_VALUE_TF32X3_FALLBACK.default.tile,
                name="pair_bias_segmented_backward_key_value_tf32x3_sm89",
                block_query=32,
                block_key=32,
                num_warps=4,
                stage_policy=_STAGES_1,
                query_budget_bytes=8192,
                key_budget_bytes=8192,
            ),
            2,
        ),
        (torch.float32,),
    ),
)
SEGMENTED_GRAD_BIAS_TARGETS: tuple[TargetProfile, ...] = ()
