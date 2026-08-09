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

import torch

from oops.core import TargetDescriptor, TargetProfile, TargetSelector, select_target_profile

from ..schedule import (
    PairWeightedAveragePhaseProfile,
    PairWeightedAverageScheduleCatalog,
    SegmentedPairWeightedAveragePhaseProfile,
    SegmentedPairWeightedAverageScheduleCatalog,
)
from . import generic as _generic
from . import sm80 as _sm80

SCHEDULES = PairWeightedAverageScheduleCatalog(
    weights=PairWeightedAveragePhaseProfile(_generic.WEIGHTS_FALLBACK, _sm80.WEIGHTS_TARGETS),
)

SEGMENTED_SCHEDULES = SegmentedPairWeightedAverageScheduleCatalog(
    softmax=SegmentedPairWeightedAveragePhaseProfile(
        _generic.SEGMENTED_SOFTMAX_FALLBACK, _sm80.SEGMENTED_SOFTMAX_TARGETS
    ),
    softmax_backward=SegmentedPairWeightedAveragePhaseProfile(
        _generic.SEGMENTED_SOFTMAX_BACKWARD_FALLBACK,
        _sm80.SEGMENTED_SOFTMAX_BACKWARD_TARGETS,
    ),
)

_DENSE_TILE_ELEMENTS = (TargetProfile(TargetSelector(backend="cuda", architectures=("sm89",)), 1 << 24),)


def dense_tile_elements(target: TargetDescriptor) -> int:
    return select_target_profile(1 << 26, target=target, profiles=_DENSE_TILE_ELEMENTS)


def _dense_contraction_alignment(target: TargetDescriptor, tokens: int) -> int:
    alignment, tile = select_target_profile((1, 1), target=target, profiles=_sm80.DENSE_CONTRACTION_LAYOUT_TARGETS)
    return alignment if tokens >= tile else 1


def _dense_average_layout_config(target: TargetDescriptor) -> tuple[int, int, int] | None:
    return select_target_profile(None, target=target, profiles=_sm80.DENSE_AVERAGE_LAYOUT_TARGETS)


def _projection_rows(target: TargetDescriptor, dtype: torch.dtype) -> tuple[int, int, int]:
    profiles = _sm80.PROJECTION_ROWS_TARGETS if dtype is torch.bfloat16 else ()
    return select_target_profile(_generic.PROJECTION_ROWS, target=target, profiles=profiles)


__all__ = ["SCHEDULES", "SEGMENTED_SCHEDULES", "dense_tile_elements"]
