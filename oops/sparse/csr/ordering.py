# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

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


def stable_destination_ordering(dst_index: Tensor, num_nodes: int, *, bounded: bool = False) -> tuple[Tensor, Tensor]:
    sorted_destinations, order = stable_index_sort(dst_index, upper_bound=num_nodes if bounded else None)
    return order, destination_boundaries(sorted_destinations, 0, num_nodes)
