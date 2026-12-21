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


def _work_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype is torch.float64 else torch.float32


def _work_points(coordinates: Tensor, index: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    points = coordinates.to(_work_dtype(coordinates.dtype))
    first = points.index_select(-2, index[0]) - points.index_select(-2, index[1])
    middle = points.index_select(-2, index[2]) - points.index_select(-2, index[1])
    last = points.index_select(-2, index[3]) - points.index_select(-2, index[2])
    return first, middle, last


def _axis(first: Tensor, middle: Tensor, last: Tensor, eps: float) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    middle_norm = (middle.square().sum(dim=-1, keepdim=True) + eps).sqrt()
    axis = middle / middle_norm
    first_plane = first - (first * axis).sum(dim=-1, keepdim=True) * axis
    last_plane = last - (last * axis).sum(dim=-1, keepdim=True) * axis
    return middle_norm, axis, first_plane, last_plane


def _indexed_signed_dihedral_native(
    coordinates: Tensor,
    index: Tensor,
    eps: float,
) -> Tensor:
    with torch.autocast(coordinates.device.type, enabled=False):
        first, middle, last = _work_points(coordinates, index)
        _, axis, first_plane, last_plane = _axis(first, middle, last, eps)
        cosine = (first_plane * last_plane).sum(dim=-1)
        sine = (torch.linalg.cross(axis, first_plane, dim=-1) * last_plane).sum(dim=-1)
        return torch.atan2(sine, cosine).to(coordinates.dtype)


def _indexed_signed_dihedral_with_gradient_native(
    coordinates: Tensor,
    index: Tensor,
    eps: float,
) -> tuple[Tensor, Tensor]:
    with torch.autocast(coordinates.device.type, enabled=False):
        first, middle, last = _work_points(coordinates, index)
        middle_norm, axis, first_plane, last_plane = _axis(first, middle, last, eps)
        first_dot = (first * axis).sum(dim=-1, keepdim=True)
        last_dot = (last * axis).sum(dim=-1, keepdim=True)
        cosine = (first_plane * last_plane).sum(dim=-1, keepdim=True)
        sine = (torch.linalg.cross(axis, first_plane, dim=-1) * last_plane).sum(dim=-1, keepdim=True)
        angle = torch.atan2(sine.squeeze(-1), cosine.squeeze(-1))
        denominator = cosine.square() + sine.square()
        cosine_gradient = -sine / denominator
        sine_gradient = cosine / denominator
        first_plane_gradient = cosine_gradient * last_plane + sine_gradient * torch.linalg.cross(
            last_plane, axis, dim=-1
        )
        last_plane_gradient = cosine_gradient * first_plane + sine_gradient * torch.linalg.cross(
            axis, first_plane, dim=-1
        )
        axis_gradient = sine_gradient * torch.linalg.cross(first_plane, last_plane, dim=-1)
        first_axis_gradient = (first_plane_gradient * axis).sum(dim=-1, keepdim=True)
        last_axis_gradient = (last_plane_gradient * axis).sum(dim=-1, keepdim=True)
        axis_gradient = (
            axis_gradient
            - first_dot * first_plane_gradient
            - first_axis_gradient * first
            - last_dot * last_plane_gradient
            - last_axis_gradient * last
        )
        gradient_first = first_plane_gradient - first_axis_gradient * axis
        gradient_last = last_plane_gradient - last_axis_gradient * axis
        gradient_middle = (axis_gradient - (axis_gradient * axis).sum(dim=-1, keepdim=True) * axis) / middle_norm
        gradient_second = -gradient_first - gradient_middle
        gradient_third = gradient_middle - gradient_last
        gradient = torch.stack((gradient_first, gradient_second, gradient_third, gradient_last), dim=-3)
        return angle.to(coordinates.dtype), gradient.to(coordinates.dtype)
