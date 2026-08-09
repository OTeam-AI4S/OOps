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

from oops.runtime import cuda_device_caps

from . import generic
from .schedule import (
    SmoothLddtMaskPlan,
    SmoothLddtPairDistancePlan,
    SmoothLddtSparsePlan,
)


def supports_smooth_lddt_loss_sparse(
    predicted_coordinates: Tensor, pair_indices: Tensor | None, true_pair_distances: Tensor
) -> bool:
    return generic._supports_sparse_layout(predicted_coordinates, pair_indices, true_pair_distances)


def supports_smooth_lddt_loss_sparse_coordinates(
    predicted_coordinates: Tensor, true_coordinates: Tensor, pair_indices: Tensor
) -> bool:
    return generic._supports_sparse_coordinates_layout(predicted_coordinates, true_coordinates, pair_indices)


def supports_smooth_lddt_loss_mask(predicted_coordinates: Tensor, true_coordinates: Tensor, lddt_mask: Tensor) -> bool:
    return generic._supports_mask_layout(predicted_coordinates, true_coordinates, lddt_mask)


def supports_smooth_lddt_pair_distances(coordinates: Tensor, pair_indices: Tensor) -> bool:
    return generic._pair_distance_layout_supported(coordinates, pair_indices)


def _dense_forward(
    predicted_coordinates: Tensor,
    true_coordinates: Tensor,
    is_nucleotide: Tensor,
    coordinates_mask: Tensor,
    nucleic_acid_cutoff: float,
    other_cutoff: float,
    multiplicity: int,
    per_sample: bool,
    return_pair_weights: bool,
    return_pair_counts: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    target = cuda_device_caps(predicted_coordinates.device)
    return generic._run_smooth_lddt_loss_dense(
        predicted_coordinates,
        true_coordinates,
        is_nucleotide,
        coordinates_mask,
        nucleic_acid_cutoff,
        other_cutoff,
        target,
        generic._accumulate_dense,
        multiplicity=multiplicity,
        per_sample=per_sample,
        return_pair_weights=return_pair_weights,
        return_pair_counts=return_pair_counts,
    )


def _mask_forward(predicted_coordinates: Tensor, true_coordinates: Tensor, lddt_mask: Tensor) -> tuple[Tensor, Tensor]:
    device = predicted_coordinates.device
    if predicted_coordinates.numel() == 0:
        return torch.ones((), device=device, dtype=torch.float32), torch.zeros(
            (1, 2), device=device, dtype=torch.float32
        )
    return generic._run_smooth_lddt_loss_mask_forward(predicted_coordinates, true_coordinates, lddt_mask)


def _mask_backward(
    grad_out: Tensor,
    predicted_coordinates: Tensor,
    true_coordinates: Tensor,
    lddt_mask: Tensor,
    accum: Tensor,
    need_grad_predicted: bool,
    need_grad_true: bool,
    plan: SmoothLddtMaskPlan | None = None,
) -> tuple[Tensor | None, Tensor | None]:
    if predicted_coordinates.numel() == 0:
        return (
            _compact_zero(predicted_coordinates) if need_grad_predicted else None,
            _compact_zero(true_coordinates) if need_grad_true else None,
        )
    return generic._run_smooth_lddt_loss_mask_backward(
        grad_out,
        predicted_coordinates,
        true_coordinates,
        lddt_mask,
        accum,
        need_grad_predicted,
        need_grad_true,
        plan,
    )


def _sparse_forward(predicted_coordinates: Tensor, pair_indices: Tensor, true_pair_distances: Tensor) -> Tensor:
    if predicted_coordinates.numel() == 0 or pair_indices.numel() == 0:
        return torch.ones((), device=predicted_coordinates.device, dtype=torch.float32)
    return generic._run_sparse_loss(predicted_coordinates, pair_indices, true_pair_distances)


def _sparse_truth_distance_shape(
    predicted_coordinates: Tensor, true_coordinates: Tensor, pair_indices: Tensor
) -> tuple[int, ...]:
    pairs = (pair_indices.numel() // 2) * torch.sym_min(1, predicted_coordinates.numel())
    return (*true_coordinates.shape[:-2], pairs)


def _sparse_coordinates_forward(
    predicted_coordinates: Tensor, true_coordinates: Tensor, pair_indices: Tensor
) -> tuple[Tensor, Tensor]:
    if predicted_coordinates.numel() == 0 or pair_indices.numel() == 0:
        device = predicted_coordinates.device
        shape = _sparse_truth_distance_shape(predicted_coordinates, true_coordinates, pair_indices)
        return torch.ones((), device=device, dtype=torch.float32), torch.empty(
            shape, device=device, dtype=torch.float32
        )
    return generic._run_smooth_lddt_loss_sparse_coordinates_forward(
        predicted_coordinates, true_coordinates, pair_indices
    )


def _sparse_backward(
    grad_out: Tensor,
    predicted_coordinates: Tensor,
    pair_indices: Tensor,
    true_pair_distances: Tensor,
    true_coordinates: Tensor | None,
    need_predicted: bool,
    need_truth: bool,
    sparse_plan: SmoothLddtSparsePlan | None = None,
    pair_plan: SmoothLddtPairDistancePlan | None = None,
) -> tuple[Tensor | None, Tensor | None]:
    if predicted_coordinates.numel() == 0 or pair_indices.numel() == 0:
        truth = true_pair_distances if true_coordinates is None else true_coordinates
        return _compact_zero(predicted_coordinates) if need_predicted else None, (
            _compact_zero(truth) if need_truth else None
        )
    return generic._run_smooth_lddt_loss_sparse_backward(
        grad_out,
        predicted_coordinates,
        pair_indices,
        true_pair_distances,
        true_coordinates,
        need_predicted,
        need_truth,
        sparse_plan,
        pair_plan,
    )


def _pair_distance_backward(
    grad_out: Tensor, coordinates: Tensor, pair_indices: Tensor, plan: SmoothLddtPairDistancePlan | None = None
) -> Tensor:
    if coordinates.numel() == 0:
        return torch.zeros_like(coordinates)
    return generic._run_pair_distances_backward(grad_out, coordinates, pair_indices, plan)


def _pair_distance_backward_plan(coordinates: Tensor, pair_indices: Tensor) -> SmoothLddtPairDistancePlan | None:
    return generic._resolve_smooth_lddt_pair_distance_backward_plan(coordinates, pair_indices)


def _mask_backward_plan(predicted_coordinates: Tensor, true_coordinates: Tensor) -> SmoothLddtMaskPlan | None:
    if predicted_coordinates.numel() == 0:
        return None
    return generic._resolve_smooth_lddt_mask_backward_plan(predicted_coordinates, true_coordinates)


def _sparse_backward_plan(
    predicted_coordinates: Tensor, pair_indices: Tensor, true_pair_distances: Tensor
) -> SmoothLddtSparsePlan | None:
    if predicted_coordinates.numel() == 0 or pair_indices.numel() == 0:
        return None
    return generic._resolve_smooth_lddt_sparse_backward_plan(predicted_coordinates, pair_indices, true_pair_distances)


def _compact_zero(value: Tensor) -> Tensor:
    return torch.zeros((1,) * value.ndim, device=value.device, dtype=value.dtype)
