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

from oops.core import TargetDescriptor, TargetSelector

from ..schedule import GateAttentionOutputScheduleCatalog, GatePhaseProfile
from . import generic as _generic
from . import sm80 as _sm80
from . import sm89 as _sm89
from . import sm90 as _sm90

_SM89_SELECTOR = TargetSelector(backend="cuda", architectures=("sm89",))

SCHEDULES = GateAttentionOutputScheduleCatalog(
    projection=GatePhaseProfile(
        _generic.PROJECTION_FALLBACK,
        (*_sm80.PROJECTION_TARGETS, *_sm89.PROJECTION_TARGETS, *_sm90.PROJECTION_TARGETS),
    ),
    linear_forward=GatePhaseProfile(
        _generic.LINEAR_FORWARD_FALLBACK,
        (*_sm80.LINEAR_TARGETS, *_sm89.LINEAR_TARGETS, *_sm90.LINEAR_TARGETS),
    ),
    backward_activation=GatePhaseProfile(
        _generic.BACKWARD_ACTIVATION_FALLBACK,
        (*_sm80.LINEAR_TARGETS, *_sm89.LINEAR_TARGETS, *_sm90.LINEAR_TARGETS),
    ),
)


def requires_tf32_rounding(target: TargetDescriptor) -> bool:
    return _SM89_SELECTOR.matches(target)


__all__ = ["SCHEDULES", "requires_tf32_rounding"]
