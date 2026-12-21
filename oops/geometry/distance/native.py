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

from oops.runtime import empty_contiguous, empty_with_dependencies


def _work_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype is torch.float64 else torch.float32


def _indexed_squared_distance_native(
    points: Tensor,
    positions: Tensor,
    point_ids: Tensor,
    target_ids: Tensor,
    mask: Tensor | None,
) -> Tensor:
    with torch.autocast(points.device.type, enabled=False):
        edges = point_ids.shape[0]
        if edges == 0:
            output = empty_contiguous((0,), device=points.device, dtype=points.dtype)
            return empty_with_dependencies(output, points, positions).to(points.dtype)
        active = (
            torch.ones(point_ids.shape, dtype=torch.bool, device=points.device)
            if mask is None
            else mask.expand(point_ids.shape)
        )
        if points.shape[0] == 0 or positions.shape[0] == 0:
            output = torch.zeros(point_ids.shape, device=points.device, dtype=points.dtype)
            return empty_with_dependencies(output, points, positions).to(points.dtype)
        work_dtype = _work_dtype(points.dtype)
        safe_source = torch.where(active, point_ids, 0).to(torch.int64)
        safe_target = torch.where(active, target_ids, 0).to(torch.int64)
        zero = torch.zeros((), device=points.device, dtype=work_dtype)
        source = torch.where(active.unsqueeze(-1), points.to(work_dtype).index_select(0, safe_source), zero)
        target = torch.where(active.unsqueeze(-1), positions.to(work_dtype).index_select(0, safe_target), zero)
        return torch.where(active, (source - target).square().sum(dim=-1), zero).to(points.dtype)


def _displacement_norm(displacement: Tensor) -> Tensor:
    squared = displacement.square().sum(dim=-1)
    zero = squared == 0
    return squared.masked_fill(zero, 1.0).sqrt().masked_fill(zero, 0.0)


def _indexed_distance_native(
    coordinates: Tensor,
    index: Tensor,
    minimum: float,
) -> Tensor:
    with torch.autocast(coordinates.device.type, enabled=False):
        work_dtype = _work_dtype(coordinates.dtype)
        points = coordinates.to(work_dtype)
        displacement = points.index_select(-2, index[0]) - points.index_select(-2, index[1])
        distance = _displacement_norm(displacement).clamp_min(minimum)
        return distance.to(coordinates.dtype)


def _indexed_distance_with_gradient_native(
    coordinates: Tensor,
    index: Tensor,
    minimum: float,
) -> tuple[Tensor, Tensor]:
    with torch.autocast(coordinates.device.type, enabled=False):
        work_dtype = _work_dtype(coordinates.dtype)
        points = coordinates.to(work_dtype)
        displacement = points.index_select(-2, index[0]) - points.index_select(-2, index[1])
        raw_distance = _displacement_norm(displacement)
        distance = raw_distance.clamp_min(minimum)
        positive = raw_distance > 0
        denominator = torch.where(positive, distance, 1.0)
        direction = torch.where(
            (positive & (raw_distance >= minimum)).unsqueeze(-1),
            displacement / denominator.unsqueeze(-1),
            0.0,
        )
        gradient = torch.stack((direction, -direction), dim=-3)
        return distance.to(coordinates.dtype), gradient.to(coordinates.dtype)
