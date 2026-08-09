# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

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

_FORWARD_HALF = replace(
    generic.SEGMENTED_FORWARD_FALLBACK.default.tile,
    name="pair_bias_segmented_forward_sm89_half",
    stage_policy=_STAGES_2_2_1,
)
_QUERY = replace(
    generic.SEGMENTED_QUERY_FALLBACK.default.tile,
    name="pair_bias_segmented_backward_query_sm89",
    block_query=64,
    block_key=32,
    num_warps=4,
    stage_policy=_STAGES_2_1,
    query_budget_bytes=8192,
)
_KEY_VALUE = replace(
    generic.SEGMENTED_KEY_VALUE_FALLBACK.default.tile,
    name="pair_bias_segmented_backward_key_value_sm89",
    block_query=32,
    block_key=64,
    num_warps=4,
    stage_policy=_STAGES_1,
    query_budget_bytes=8192,
    key_budget_bytes=8192,
)
_BIAS = replace(generic.SEGMENTED_GRAD_BIAS_FALLBACK.default.tile, block_query=64, block_key=32)


def _bf16(tile: AttentionTileConfig, *widths: int, programs: int = 4) -> tuple[SegmentedAttentionRule, ...]:
    config = SegmentedAttentionConfig(tile, programs_per_multiprocessor=programs)
    return tuple(SegmentedAttentionRule(config, (torch.bfloat16,), head_size=width) for width in widths)


SEGMENTED_FORWARD_TARGETS = _seg_delta(
    *_bf16(replace(_FORWARD_HALF, maxnreg=128), 32, 64, programs=8),
    *_bf16(replace(_FORWARD_HALF, maxnreg=168), 48, programs=8),
    SegmentedAttentionRule(SegmentedAttentionConfig(_FORWARD_HALF, 2), HALF_DTYPES),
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
    *_bf16(replace(_QUERY, stage_policy=_STAGES_2_2_1, maxnreg=168), 48),
    *_bf16(replace(_QUERY, stage_policy=_STAGES_2_2_1), 64),
    SegmentedAttentionRule(SegmentedAttentionConfig(_QUERY, 4), _ALL_DTYPES),
)
SEGMENTED_KEY_VALUE_TARGETS = _seg_delta(
    *_bf16(replace(_KEY_VALUE, stage_policy=_STAGES_2_1, maxnreg=168), 32, programs=8),
    SegmentedAttentionRule(SegmentedAttentionConfig(_KEY_VALUE, 4), _ALL_DTYPES),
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
SEGMENTED_GRAD_BIAS_TARGETS = _seg_delta(
    *_bf16(_BIAS, 48),
    SegmentedAttentionRule(
        replace(generic.SEGMENTED_GRAD_BIAS_FALLBACK.default, programs_per_multiprocessor=4), HALF_DTYPES
    ),
)
PAIRED_GRAD_BIAS: TargetProfile[SegmentedAttentionRule | None] = TargetProfile(_SM89, _bf16(_BIAS, 64)[0])
