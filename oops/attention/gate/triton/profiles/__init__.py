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

from oops.core import LaunchProfileDelta, TargetDescriptor, TargetProfile, TargetSelector
from oops.runtime import HALF_DTYPES

from ..schedule import (
    GateAttentionOutputScheduleCatalog,
    GateMultiplyConfig,
    GateMultiplyProblem,
    GatePhaseProfile,
    GateProjectionConfig,
    GateProjectionProblem,
    GateProjectionRule,
)
from . import generic as _generic
from . import sm80 as _sm80

_SM89 = TargetSelector(backend="cuda", architectures=("sm89",))
_SM89_PROJECTION = TargetProfile(
    _SM89,
    LaunchProfileDelta[GateProjectionProblem, GateProjectionConfig](
        default=GateProjectionConfig(
            block_rows=16, block_gate=32, block_reduction=32, num_stages=2, prefer_flat_grid=True
        ),
        rules=(
            GateProjectionRule(
                GateProjectionConfig(64, 64, 64, 4, 3, prefer_flat_grid=True), HALF_DTYPES, min_values=1 << 14
            ),
        ),
    ),
)
_SM89_MULTIPLY = TargetProfile(
    _SM89,
    LaunchProfileDelta[GateMultiplyProblem, GateMultiplyConfig](
        default=replace(_generic.MULTIPLY_FALLBACK.default, prefer_flat_grid=True)
    ),
)
_MULTIPLY = GatePhaseProfile(_generic.MULTIPLY_FALLBACK, (*_sm80.MULTIPLY_TARGETS, _SM89_MULTIPLY))

SCHEDULES = GateAttentionOutputScheduleCatalog(
    projection=GatePhaseProfile(_generic.PROJECTION_FALLBACK, (*_sm80.PROJECTION_TARGETS, _SM89_PROJECTION)),
    multiply_forward=_MULTIPLY,
    multiply_backward=_MULTIPLY,
)


def requires_tf32_rounding(target: TargetDescriptor) -> bool:
    return _SM89.matches(target)


__all__ = ["SCHEDULES", "requires_tf32_rounding"]
