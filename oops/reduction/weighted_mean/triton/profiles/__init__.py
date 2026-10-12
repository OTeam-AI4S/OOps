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

from ..schedule import WeightedMeanBackwardSchedule, WeightedMeanForwardSchedule
from . import sm80, sm89, sm90
from .generic import BACKWARD_PROFILE, FORWARD_PROFILE

WEIGHTED_MEAN_FORWARD_SCHEDULE = WeightedMeanForwardSchedule(
    generic=FORWARD_PROFILE,
    target_deltas=(
        *sm80.FORWARD_TARGETS,
        *sm89.FORWARD_TARGETS,
        *sm90.FORWARD_TARGETS,
    ),
)

WEIGHTED_MEAN_BACKWARD_SCHEDULE = WeightedMeanBackwardSchedule(
    generic=BACKWARD_PROFILE,
    target_deltas=(
        *sm80.BACKWARD_TARGETS,
        *sm89.BACKWARD_TARGETS,
        *sm90.BACKWARD_TARGETS,
    ),
)

__all__ = ["WEIGHTED_MEAN_BACKWARD_SCHEDULE", "WEIGHTED_MEAN_FORWARD_SCHEDULE"]
