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


def _linear_flat_bottom_energy_native(
    value: Tensor,
    slope: Tensor,
    lower_bound: Tensor,
    upper_bound: Tensor,
) -> Tensor:
    with torch.autocast(value.device.type, enabled=False):
        value, slope, lower_bound, upper_bound = torch.broadcast_tensors(value, slope, lower_bound, upper_bound)
        above = value > upper_bound
        below = (value < lower_bound) & ~above
        zero = torch.zeros_like(value)
        above_slope = torch.where(above, slope, zero)
        above_value = torch.where(above, value, zero)
        above_upper_bound = torch.where(above, upper_bound, zero)
        below_slope = torch.where(below, slope, zero)
        below_value = torch.where(below, value, zero)
        below_lower_bound = torch.where(below, lower_bound, zero)
        above_energy = above_slope * (above_value - above_upper_bound)
        below_energy = below_slope * (below_lower_bound - below_value)
        return torch.where(above, above_energy, below_energy)


def _linear_flat_bottom_derivative_native(
    value: Tensor,
    slope: Tensor,
    lower_bound: Tensor,
    upper_bound: Tensor,
) -> Tensor:
    with torch.autocast(value.device.type, enabled=False):
        value, slope, lower_bound, upper_bound = torch.broadcast_tensors(value, slope, lower_bound, upper_bound)
        above = value > upper_bound
        below = (value < lower_bound) & ~above
        zero = torch.zeros_like(value)
        above_slope = torch.where(above, slope, zero)
        below_slope = torch.where(below, slope, zero)
        return torch.where(above, above_slope, torch.where(below, -below_slope, zero))
