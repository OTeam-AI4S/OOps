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

from ..schedule import (
    FactorizedLinearPhaseProfile,
    FactorizedLinearScheduleCatalog,
    SegmentedFactorizedLinearPhaseProfile,
    SegmentedFactorizedLinearScheduleCatalog,
)
from . import generic as _generic
from . import sm80 as _sm80
from . import sm89 as _sm89
from . import sm90 as _sm90

SCHEDULES = FactorizedLinearScheduleCatalog(
    pair_projection=FactorizedLinearPhaseProfile(
        _generic.PAIR_PROJECTION_FALLBACK,
        (*_sm80.PAIR_PROJECTION_TARGETS, *_sm89.PAIR_PROJECTION_TARGETS, *_sm90.PAIR_PROJECTION_TARGETS),
    ),
    token_projection=FactorizedLinearPhaseProfile(_generic.TOKEN_PROJECTION_FALLBACK, _sm89.TOKEN_PROJECTION_TARGETS),
    token_reduction=FactorizedLinearPhaseProfile(_generic.TOKEN_REDUCTION_FALLBACK, _sm89.TOKEN_REDUCTION_TARGETS),
    backward_gemm=FactorizedLinearPhaseProfile(_generic.BACKWARD_GEMM_FALLBACK, _sm89.BACKWARD_GEMM_TARGETS),
    weight_backward=FactorizedLinearPhaseProfile(_generic.WEIGHT_BACKWARD_FALLBACK, _sm89.WEIGHT_BACKWARD_TARGETS),
    bias_reduction=FactorizedLinearPhaseProfile(_generic.BIAS_REDUCTION_FALLBACK),
    partial_reduction=FactorizedLinearPhaseProfile(_generic.PARTIAL_REDUCTION_FALLBACK),
)
SEGMENTED_SCHEDULES = SegmentedFactorizedLinearScheduleCatalog(
    token_projection=SegmentedFactorizedLinearPhaseProfile(
        _generic.SEGMENTED_TOKEN_PROJECTION_FALLBACK,
        _sm89.SEGMENTED_TOKEN_PROJECTION_TARGETS,
    ),
    pair_projection=SegmentedFactorizedLinearPhaseProfile(
        _generic.SEGMENTED_PAIR_PROJECTION_FALLBACK,
        (
            *_sm80.SEGMENTED_PAIR_PROJECTION_TARGETS,
            *_sm89.SEGMENTED_PAIR_PROJECTION_TARGETS,
            *_sm90.SEGMENTED_PAIR_PROJECTION_TARGETS,
        ),
    ),
    token_reduction=SegmentedFactorizedLinearPhaseProfile(
        _generic.SEGMENTED_TOKEN_REDUCTION_FALLBACK,
        (*_sm80.SEGMENTED_TOKEN_REDUCTION_TARGETS, *_sm89.SEGMENTED_TOKEN_REDUCTION_TARGETS),
    ),
)

__all__ = ["SCHEDULES", "SEGMENTED_SCHEDULES"]
