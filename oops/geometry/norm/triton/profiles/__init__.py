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

from ..schedule import SmoothedVectorNormSchedule
from . import sm80, sm89, sm90
from .generic import (
    SMOOTHED_VECTOR_NORM_DENSE_BACKWARD_FALLBACK,
    SMOOTHED_VECTOR_NORM_DENSE_FORWARD_FALLBACK,
    SMOOTHED_VECTOR_NORM_RAGGED_FALLBACK,
)

SMOOTHED_VECTOR_NORM_SCHEDULE = SmoothedVectorNormSchedule(
    dense_forward=SMOOTHED_VECTOR_NORM_DENSE_FORWARD_FALLBACK,
    dense_backward=SMOOTHED_VECTOR_NORM_DENSE_BACKWARD_FALLBACK,
    ragged=SMOOTHED_VECTOR_NORM_RAGGED_FALLBACK,
    dense_forward_deltas=(
        *sm80.DENSE_FORWARD_TARGETS,
        *sm89.DENSE_FORWARD_TARGETS,
        *sm90.DENSE_FORWARD_TARGETS,
    ),
    dense_backward_deltas=(
        *sm80.DENSE_BACKWARD_TARGETS,
        *sm89.DENSE_BACKWARD_TARGETS,
        *sm90.DENSE_BACKWARD_TARGETS,
    ),
    ragged_deltas=(
        *sm80.RAGGED_TARGETS,
        *sm89.RAGGED_TARGETS,
        *sm90.RAGGED_TARGETS,
    ),
)

__all__ = ["SMOOTHED_VECTOR_NORM_SCHEDULE"]
