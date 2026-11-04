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

import torch

from oops.core import TargetDescriptor, select_target_profile

from ..schedule import (
    PairWeightedAveragePhaseProfile,
    PairWeightedAverageScheduleCatalog,
    SegmentedPairWeightedAveragePhaseProfile,
    SegmentedPairWeightedAverageScheduleCatalog,
)
from . import generic as _generic
from . import sm80 as _sm80
from . import sm89 as _sm89

SCHEDULES = PairWeightedAverageScheduleCatalog(
    weights=PairWeightedAveragePhaseProfile(
        _generic.WEIGHTS_FALLBACK,
        (*_sm80.WEIGHTS_TARGETS, *_sm89.WEIGHTS_TARGETS),
    ),
)

SEGMENTED_SCHEDULES = SegmentedPairWeightedAverageScheduleCatalog(
    softmax=SegmentedPairWeightedAveragePhaseProfile(
        _generic.SEGMENTED_SOFTMAX_FALLBACK,
        (*_sm80.SEGMENTED_SOFTMAX_TARGETS, *_sm89.SEGMENTED_SOFTMAX_TARGETS),
    ),
    softmax_backward=SegmentedPairWeightedAveragePhaseProfile(
        _generic.SEGMENTED_SOFTMAX_BACKWARD_FALLBACK,
        (*_sm80.SEGMENTED_SOFTMAX_BACKWARD_TARGETS, *_sm89.SEGMENTED_SOFTMAX_BACKWARD_TARGETS),
    ),
)


def dense_tile_elements(target: TargetDescriptor) -> int:
    return select_target_profile(1 << 26, target=target, profiles=_sm89.DENSE_TILE_ELEMENTS_TARGETS)


def _dense_average_layout_config(target: TargetDescriptor) -> tuple[int, int, int]:
    return select_target_profile(
        _generic.DENSE_AVERAGE_LAYOUT_CONFIG,
        target=target,
        profiles=(*_sm80.DENSE_AVERAGE_LAYOUT_TARGETS, *_sm89.DENSE_AVERAGE_LAYOUT_TARGETS),
    )


def _projection_rows(target: TargetDescriptor, dtype: torch.dtype) -> tuple[int, int, int]:
    del dtype
    return select_target_profile(
        _generic.PROJECTION_ROWS,
        target=target,
        profiles=(*_sm80.PROJECTION_ROWS_TARGETS, *_sm89.PROJECTION_ROWS_TARGETS),
    )


def sparse_affine_block_limit(target: TargetDescriptor, block_bytes: int) -> int:
    default_workspace = _generic.SPARSE_AFFINE_WORKSPACE_BYTES
    extra_workspace = select_target_profile(
        default_workspace,
        target=target,
        profiles=(*_sm80.SPARSE_AFFINE_WORKSPACE_TARGETS, *_sm89.SPARSE_AFFINE_WORKSPACE_TARGETS),
    )
    multiprocessors = target.resources.multiprocessor_count or 0
    # Spend extra workspace only to supply a block per multiprocessor.
    return max(1, default_workspace // block_bytes, min(multiprocessors, extra_workspace // block_bytes))


__all__ = ["SCHEDULES", "SEGMENTED_SCHEDULES", "dense_tile_elements", "sparse_affine_block_limit"]
