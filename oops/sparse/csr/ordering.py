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

from .sorting import stable_index_sort
from .triton.boundaries import _launch_destination_boundaries


def destination_boundaries(sorted_destinations: Tensor, first_node: int, num_nodes: int) -> Tensor:
    if sorted_destinations.is_cuda:
        return _launch_destination_boundaries(sorted_destinations, first_node, num_nodes)
    nodes = torch.arange(first_node, first_node + num_nodes + 1, device=sorted_destinations.device, dtype=torch.long)
    if sorted_destinations.ndim > 1:
        nodes = nodes.expand(*sorted_destinations.shape[:-1], -1).contiguous()
    return torch.searchsorted(sorted_destinations, nodes)


def stable_destination_ordering(dst_index: Tensor, num_nodes: int) -> tuple[Tensor, Tensor]:
    sorted_destinations, order = stable_index_sort(dst_index)
    return order, destination_boundaries(sorted_destinations, 0, num_nodes)
