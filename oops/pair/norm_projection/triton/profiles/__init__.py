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

from ..schedule import NormProjectionPhaseProfile, NormProjectionScheduleCatalog
from . import generic as _generic
from . import sm80 as _sm80
from . import sm89 as _sm89
from . import sm90 as _sm90

SCHEDULES = NormProjectionScheduleCatalog(
    forward=NormProjectionPhaseProfile(
        _generic.ROW_FALLBACK,
        (*_sm80.FORWARD_TARGETS, *_sm89.FORWARD_TARGETS, *_sm90.FORWARD_TARGETS),
    ),
    input_backward=NormProjectionPhaseProfile(
        _generic.ROW_FALLBACK,
        (*_sm80.INPUT_BACKWARD_TARGETS, *_sm89.INPUT_BACKWARD_TARGETS, *_sm90.INPUT_BACKWARD_TARGETS),
    ),
    parameter_backward=NormProjectionPhaseProfile(
        _generic.PARAMETER_BACKWARD_FALLBACK,
        (
            *_sm80.PARAMETER_BACKWARD_TARGETS,
            *_sm89.PARAMETER_BACKWARD_TARGETS,
            *_sm90.PARAMETER_BACKWARD_TARGETS,
        ),
    ),
    parameter_reduction=NormProjectionPhaseProfile(_generic.PARAMETER_REDUCTION_FALLBACK),
)

__all__ = ["SCHEDULES"]
