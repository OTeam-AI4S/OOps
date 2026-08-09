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

from dataclasses import dataclass
from functools import lru_cache

from oops.core import (
    TargetDescriptor,
    TargetProfile,
    TargetSelector,
    select_target_profile,
    validate_positive_parameters,
)
from oops.core._math import _ceil_div, _next_power_of_two
from oops.runtime import CUDA_MAX_GRID_YZ


@dataclass(frozen=True, slots=True)
class SumScanPlan:
    block_edges: int
    block_features: int
    chunks: int
    wave_chunks: int
    wave_features: int
    num_warps: int = 4
    merge_rows: int = 1


_SUM_SCAN_MERGE_ROWS = (TargetProfile(TargetSelector(backend="cuda", architectures=("sm80", "sm89")), 16),)


@lru_cache(maxsize=1024)
def resolve_sum_scan_plan(
    edges: int,
    features: int,
    itemsize: int,
    multiprocessors: int,
    workspace_bytes: int = 16 << 20,
    *,
    target: TargetDescriptor | None = None,
) -> SumScanPlan:
    validate_positive_parameters(edges=edges, features=features, multiprocessors=multiprocessors)
    block_features = min(8, _next_power_of_two(features))
    feature_tiles = _ceil_div(features, block_features)
    target_programs = multiprocessors * 4
    minimum_edges = _next_power_of_two(_ceil_div(4 * 32, block_features))
    block_edges = min(
        256,
        _next_power_of_two(edges),
        max(minimum_edges, _next_power_of_two(_ceil_div(edges * feature_tiles, target_programs))),
    )
    chunks = _ceil_div(edges, block_edges)
    minimum_features = min(features, block_features)
    if workspace_bytes < 4 * minimum_features * itemsize:
        raise ValueError("CSR sum workspace cannot hold one edge chunk and its carry")
    capacity = workspace_bytes // (2 * itemsize)
    wave_chunks = min(chunks, max(1, capacity // minimum_features - 1))
    feature_capacity = min(CUDA_MAX_GRID_YZ * block_features, capacity // (wave_chunks + 1))
    if features <= feature_capacity:
        padded_features = _ceil_div(features, block_features) * block_features
        wave_features = padded_features if padded_features <= feature_capacity else features
    else:
        wave_features = feature_capacity // block_features * block_features
    merge_rows = select_target_profile(1, target=target, profiles=_SUM_SCAN_MERGE_ROWS)
    return SumScanPlan(block_edges, block_features, chunks, wave_chunks, wave_features, merge_rows=merge_rows)
