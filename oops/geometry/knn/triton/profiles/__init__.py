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

from ..schedule import MaskedKnnSchedule
from . import sm80, sm89, sm90
from .generic import (
    MASKED_KNN_BACKWARD_ATOMIC_FALLBACK,
    MASKED_KNN_BACKWARD_DETERMINISTIC_FALLBACK,
    MASKED_KNN_FALLBACK,
)

MASKED_KNN = MaskedKnnSchedule(
    forward=MASKED_KNN_FALLBACK,
    forward_deltas=(*sm80.MASKED_KNN_TARGETS, *sm89.MASKED_KNN_TARGETS, *sm90.MASKED_KNN_TARGETS),
    backward_atomic=MASKED_KNN_BACKWARD_ATOMIC_FALLBACK,
    backward_atomic_deltas=(*sm89.MASKED_KNN_BACKWARD_ATOMIC_TARGETS,),
    backward_deterministic=MASKED_KNN_BACKWARD_DETERMINISTIC_FALLBACK,
    backward_deterministic_deltas=(*sm89.MASKED_KNN_BACKWARD_DETERMINISTIC_TARGETS,),
)

__all__ = ["MASKED_KNN"]
