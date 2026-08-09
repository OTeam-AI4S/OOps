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

from ..schedule import SegmentedOuterProductMeanPhaseProfile, SegmentedOuterProductMeanScheduleCatalog
from . import generic as _generic
from . import sm80 as _sm80
from . import sm89 as _sm89
from . import sm90 as _sm90
from .generic import (
    BACKWARD_PAIR_FALLBACK,
    CONTRACTION_FALLBACK,
    CONTRACTION_WORKSPACE_BYTES,
    DUAL_PROJECTION_FALLBACK,
    TAIL_FALLBACK,
)
from .sm80 import DENSE_FORWARD_WORKSPACE_TARGETS, DUAL_PROJECTION_TARGETS, TAIL_TARGETS

BACKWARD_PAIR_TARGETS = (*_sm80.BACKWARD_PAIR_TARGETS, _sm89.BACKWARD_PAIR_HALF_TARGET)

SEGMENTED_SCHEDULES = SegmentedOuterProductMeanScheduleCatalog(
    outer=SegmentedOuterProductMeanPhaseProfile(
        _generic.SEGMENTED_OUTER_FALLBACK,
        _sm80.SEGMENTED_OUTER_TARGETS + _sm90.SEGMENTED_OUTER_TARGETS,
    ),
    count=SegmentedOuterProductMeanPhaseProfile(_generic.SEGMENTED_COUNT_FALLBACK, _sm80.SEGMENTED_COUNT_TARGETS),
    pair_backward=SegmentedOuterProductMeanPhaseProfile(
        _generic.SEGMENTED_PAIR_BACKWARD_FALLBACK,
        _sm80.SEGMENTED_PAIR_BACKWARD_TARGETS + _sm90.SEGMENTED_PAIR_BACKWARD_TARGETS,
    ),
    mask_backward=SegmentedOuterProductMeanPhaseProfile(
        _generic.SEGMENTED_MASK_BACKWARD_FALLBACK,
        _sm80.SEGMENTED_MASK_BACKWARD_TARGETS,
    ),
    workspace_targets=_sm89.SEGMENTED_WORKSPACE_TARGETS,
)

__all__ = [
    "BACKWARD_PAIR_FALLBACK",
    "BACKWARD_PAIR_TARGETS",
    "CONTRACTION_FALLBACK",
    "CONTRACTION_WORKSPACE_BYTES",
    "DENSE_FORWARD_WORKSPACE_TARGETS",
    "DUAL_PROJECTION_FALLBACK",
    "DUAL_PROJECTION_TARGETS",
    "SEGMENTED_SCHEDULES",
    "TAIL_FALLBACK",
    "TAIL_TARGETS",
]
