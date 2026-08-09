# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import replace
from typing import cast

import torch

from oops.attention.flash.triton import (
    AttentionLaunchContext,
    AttentionLaunchRule,
    AttentionStagePolicy,
    AttentionTileConfig,
)
from oops.attention.flash.triton.schedule import (
    SegmentedAttentionConfig,
    SegmentedAttentionProblem,
    SegmentedAttentionRule,
)
from oops.core import LaunchProfile, LaunchProfileDelta, TargetProfile, TargetSelector
from oops.runtime import HALF_DTYPES

from . import generic

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))
_PROGRAMS_PER_SM = 8


def _delta(*rules: AttentionLaunchRule) -> tuple[TargetProfile, ...]:
    return (TargetProfile(_SM90, LaunchProfileDelta[AttentionLaunchContext, AttentionTileConfig](rules=rules)),)


FORWARD_TARGETS: tuple[TargetProfile, ...] = ()
PREPROCESS_TARGETS: tuple[TargetProfile, ...] = ()
QUERY_TARGETS: tuple[TargetProfile, ...] = ()
QUERY_TF32X3_TARGETS: tuple[TargetProfile, ...] = ()
KEY_VALUE_TARGETS: tuple[TargetProfile, ...] = ()
KEY_VALUE_TF32X3_TARGETS: tuple[TargetProfile, ...] = ()
GRAD_BIAS_TARGETS = _delta(
    AttentionLaunchRule(
        replace(generic.GRAD_BIAS_FALLBACK.default, name="pair_bias_grad_bias_sm90_half", block_query=64, block_key=32),
        min_query_length=64,
        min_block_channel=32,
        max_block_channel=64,
        element_sizes=(2,),
    ),
)
WIDE_TF32X3_MAXNREG: tuple[TargetProfile[int | None], ...] = ()
STREAMED_TOKEN_STEPS: tuple[TargetProfile[int | None], ...] = ()


def _segmented_delta(
    profile: LaunchProfile[SegmentedAttentionProblem, SegmentedAttentionConfig],
    *rules: SegmentedAttentionRule,
    programs: int = _PROGRAMS_PER_SM,
) -> tuple[TargetProfile, ...]:
    # One persistent CTA per SM leaves the memory pipeline underoccupied.
    def resident(config: SegmentedAttentionConfig) -> SegmentedAttentionConfig:
        return replace(config, programs_per_multiprocessor=programs)

    return (
        TargetProfile(
            _SM90,
            LaunchProfileDelta(
                default=resident(profile.default),
                rules=tuple(
                    replace(cast(SegmentedAttentionRule, rule), config=resident(rule.config))
                    for rule in (*rules, *profile.rules)
                ),
            ),
        ),
    )


def _bf16(tile: AttentionTileConfig, *widths: int, maxnreg: int | None = None) -> tuple[SegmentedAttentionRule, ...]:
    config = SegmentedAttentionConfig(replace(tile, maxnreg=maxnreg), programs_per_multiprocessor=_PROGRAMS_PER_SM)
    return tuple(SegmentedAttentionRule(config, (torch.bfloat16,), head_size=width) for width in widths)


_QUERY = replace(generic.SEGMENTED_QUERY_FALLBACK.default.tile, query_budget_bytes=8192)
_KEY_VALUE = replace(
    generic.SEGMENTED_KEY_VALUE_FALLBACK.default.tile,
    num_warps=4,
    stage_policy=AttentionStagePolicy(rules=(), fallback=2),
)
_BIAS = replace(
    generic.SEGMENTED_GRAD_BIAS_FALLBACK.default.tile, block_query=64, block_key=32, query_budget_bytes=8192
)

SEGMENTED_FORWARD_TARGETS = _segmented_delta(
    generic.SEGMENTED_FORWARD_FALLBACK,
    *_bf16(generic.SEGMENTED_FORWARD_FALLBACK.default.tile, 32, 48, 64, maxnreg=128),
)
SEGMENTED_PREPROCESS_TARGETS = _segmented_delta(generic.SEGMENTED_PREPROCESS_FALLBACK)
SEGMENTED_QUERY_TARGETS = _segmented_delta(
    generic.SEGMENTED_QUERY_FALLBACK,
    *_bf16(_QUERY, 32, maxnreg=168),
    *_bf16(_QUERY, 48, 64, maxnreg=128),
    programs=3,
)
SEGMENTED_KEY_VALUE_TARGETS = _segmented_delta(
    generic.SEGMENTED_KEY_VALUE_FALLBACK,
    *_bf16(_KEY_VALUE, 32, maxnreg=128),
    *_bf16(_KEY_VALUE, 48, 64, maxnreg=168),
)
SEGMENTED_KEY_VALUE_TF32X3_TARGETS = _segmented_delta(generic.SEGMENTED_KEY_VALUE_TF32X3_FALLBACK)
SEGMENTED_GRAD_BIAS_TARGETS = _segmented_delta(
    generic.SEGMENTED_GRAD_BIAS_FALLBACK,
    *_bf16(replace(_BIAS, block_key=64), 32),
    *_bf16(_BIAS, 48, 64, maxnreg=168),
    SegmentedAttentionRule(replace(generic.SEGMENTED_GRAD_BIAS_FALLBACK.default, tile=_BIAS), HALF_DTYPES),
)
PAIRED_GRAD_BIAS: TargetProfile[SegmentedAttentionRule | None] = TargetProfile(_SM90, _bf16(_BIAS, 32, maxnreg=168)[0])
