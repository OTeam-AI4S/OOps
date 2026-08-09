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
from torch import Tensor

from oops.runtime import cuda_device_caps, is_compiling, is_external_fake
from oops.runtime.cuda import MAX_FEATURE_TILES

from ...csr.triton.backend import flat_features, sum_csr, supports_reduction_layout
from . import max_fixed, softmax_fixed
from .profiles import resolve_softmax_fragments


def supports_segment_sum(values: Tensor, row_offsets: Tensor) -> bool:
    return supports_reduction_layout(values, row_offsets)


def supports_segment_max(values: Tensor, row_offsets: Tensor, out_segments: int) -> bool:
    if not supports_reduction_layout(values, row_offsets):
        return False
    return _static_features(values, out_segments) <= MAX_FEATURE_TILES * max_fixed.MAX_BLOCK_FEATURES


def supports_segment_softmax(logits: Tensor, row_offsets: Tensor, inferred_segments: int) -> bool:
    if not supports_reduction_layout(logits, row_offsets):
        return False
    features = _static_features(logits, inferred_segments)
    if features <= MAX_FEATURE_TILES:
        return True
    target = None if is_external_fake(logits) else cuda_device_caps(logits.device)
    config = resolve_softmax_fragments(target)
    _, _, tiles = softmax_fixed._feature_grid_shape(
        logits.shape[0], inferred_segments, features, config.min_block_features
    )
    return tiles <= MAX_FEATURE_TILES


def _static_features(values: Tensor, segments: int) -> int:
    # The concrete launch plan checks the grid for dynamic inputs.
    count = values.numel()
    if is_compiling() or isinstance(count, torch.SymInt) or isinstance(segments, torch.SymInt):
        return 0
    return flat_features(values) if count and segments else 0


def _execute_segment_sum_forward(
    values: Tensor, row_offsets: Tensor, segment_ids: Tensor | None, out_segments: int, inferred_segments: int
) -> Tensor:
    return sum_csr(values, row_offsets, out_segments, inferred_segments, segment_ids)
