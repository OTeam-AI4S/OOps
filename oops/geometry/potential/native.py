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

import math

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import broadcast_shapes, empty_with_dependencies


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


def _reduce_broadcast(value: Tensor, shape: torch.Size) -> Tensor:
    while value.ndim > len(shape):
        value = value.sum(dim=0)
    for axis, size in enumerate(shape):
        if size == 1 and value.shape[axis] != 1:
            value = value.sum(dim=axis, keepdim=True)
    return value


def _chain_center_separation_native(
    coordinates: Tensor,
    atom_chain: Tensor,
    atom_mask: Tensor,
    num_chains: int,
    chain_pair_index: Tensor,
    lower_bound: Tensor,
    slope: Tensor,
    compute_gradient: bool,
) -> Tensor | tuple[Tensor, Tensor]:
    with torch.autocast(coordinates.device.type, enabled=False):
        pair_shape = broadcast_shapes(
            (*coordinates.shape[:-2], chain_pair_index.shape[1]), lower_bound.shape, slope.shape, symbolic=True
        )
        if statically_known_true(math.prod(pair_shape) == 0):
            zero = empty_with_dependencies(coordinates.new_zeros(()), coordinates, lower_bound, slope).square()
            energy = zero.expand(pair_shape).sum(dim=-1)
            return (energy, zero.expand_as(coordinates)) if compute_gradient else energy

        storage_chains = torch.sym_max(num_chains, 1) if isinstance(num_chains, torch.SymInt) else max(num_chains, 1)
        coordinate_dtype = coordinates.dtype
        work_dtype = torch.float32 if coordinate_dtype in (torch.float16, torch.bfloat16) else coordinate_dtype
        safe_chain = torch.where(atom_mask, atom_chain, atom_chain.new_zeros(())).to(torch.int64)
        counts_storage = torch.zeros((storage_chains,), dtype=torch.int64, device=coordinates.device).scatter_add(
            0,
            safe_chain,
            atom_mask.to(torch.int64),
        )
        masked_coordinates = torch.where(atom_mask[:, None], coordinates, coordinates.new_zeros(()))
        moved_coordinates = masked_coordinates.movedim(-2, 0).to(work_dtype)
        centers_storage = moved_coordinates.new_zeros((storage_chains, *moved_coordinates.shape[1:])).index_add(
            0,
            safe_chain,
            moved_coordinates,
        )
        centers = centers_storage.movedim(0, -2).narrow(-2, 0, num_chains)
        counts = counts_storage.narrow(0, 0, num_chains)
        centers = (centers / counts.clamp_min(1).unsqueeze(-1)).to(coordinate_dtype)

        pair_index = chain_pair_index.to(torch.int64)
        displacement = centers.index_select(-2, pair_index[0]) - centers.index_select(-2, pair_index[1])
        raw_distance = torch.linalg.vector_norm(displacement, dim=-1)
        distance = raw_distance.clamp_min(0.0)
        upper_bound = distance.new_tensor(float("inf"))
        energy = _linear_flat_bottom_energy_native(distance, slope, lower_bound, upper_bound).sum(dim=-1)
        if not compute_gradient:
            return energy

        positive = raw_distance > 0
        denominator = torch.where(positive, distance, 1.0)
        direction = torch.where(
            (positive & (raw_distance >= 0.0)).unsqueeze(-1),
            displacement / denominator.unsqueeze(-1),
            0.0,
        )
        distance_gradient = torch.stack((direction, -direction), dim=-3)
        derivative = _linear_flat_bottom_derivative_native(distance, slope, lower_bound, upper_bound)
        derivative = _reduce_broadcast(derivative, distance.shape)
        contributions = derivative[..., None, :, None] * distance_gradient
        moved_contributions = contributions.flatten(-3, -2).movedim(-2, 0).to(work_dtype)
        center_gradient_storage = moved_contributions.new_zeros(
            (storage_chains, *moved_contributions.shape[1:])
        ).index_add(
            0,
            pair_index.flatten(),
            moved_contributions,
        )
        center_gradient = center_gradient_storage.movedim(0, -2).to(coordinate_dtype)
        gathered = center_gradient.index_select(-2, safe_chain)
        atom_denominator = counts_storage.clamp_min(1).index_select(0, safe_chain).unsqueeze(-1)
        atom_gradient = torch.where(atom_mask[:, None], gathered / atom_denominator, gathered.new_zeros(()))
        return energy, atom_gradient
