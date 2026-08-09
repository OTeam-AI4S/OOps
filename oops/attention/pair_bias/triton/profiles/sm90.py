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

from oops.attention.flash.triton import AttentionLaunchContext, AttentionLaunchRule, AttentionTileConfig
from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from . import generic

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))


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

SEGMENTED_FORWARD_TARGETS: tuple[TargetProfile, ...] = ()
SEGMENTED_PREPROCESS_TARGETS: tuple[TargetProfile, ...] = ()
SEGMENTED_QUERY_TARGETS: tuple[TargetProfile, ...] = ()
SEGMENTED_KEY_VALUE_TARGETS: tuple[TargetProfile, ...] = ()
SEGMENTED_KEY_VALUE_TF32X3_TARGETS: tuple[TargetProfile, ...] = ()
SEGMENTED_GRAD_BIAS_TARGETS: tuple[TargetProfile, ...] = ()
