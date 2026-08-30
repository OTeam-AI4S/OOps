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

from oops.core import TargetSelector
from oops.runtime import (
    cuda_device_caps,
    cuda_device_context,
    forward_mode_active,
    native_autograd,
    needs_grad,
    plain_tensor_call,
)

from . import generic, kernel, sm89
from .backward import _backward

_SCORE_MERGE_TARGET = TargetSelector(backend="cuda", architectures=("sm89",))


def segmented_masked_knn(
    coordinates: Tensor,
    mask: Tensor,
    offsets: Tensor,
    batch_indices: Tensor,
    num_neighbors: int,
    eps: float,
) -> tuple[Tensor, Tensor, Tensor]:
    if needs_grad(coordinates) or not plain_tensor_call(coordinates, mask, offsets, batch_indices):
        return _segmented_masked_knn(
            coordinates,
            mask.detach() if mask.requires_grad else mask,
            offsets,
            batch_indices,
            num_neighbors,
            eps,
        )
    return _run_forward(
        coordinates,
        mask,
        offsets,
        batch_indices,
        num_neighbors,
        eps,
    )


@torch.library.custom_op("oops::_segmented_masked_knn", mutates_args=(), device_types="cuda")
def _segmented_masked_knn(
    coordinates: Tensor,
    mask: Tensor,
    offsets: Tensor,
    batch_indices: Tensor,
    num_neighbors: int,
    eps: float,
) -> tuple[Tensor, Tensor, Tensor]:
    return _run_forward(coordinates, mask, offsets, batch_indices, num_neighbors, eps)


def _run_forward(
    coordinates: Tensor,
    mask: Tensor,
    offsets: Tensor,
    batch_indices: Tensor,
    num_neighbors: int,
    eps: float,
) -> tuple[Tensor, Tensor, Tensor]:
    target = cuda_device_caps(coordinates.device)
    return generic._run_segmented_masked_knn(
        coordinates,
        mask,
        offsets,
        batch_indices,
        num_neighbors,
        eps,
        target,
        score_merge=sm89._merge_scores if _SCORE_MERGE_TARGET.matches(target) else kernel._merge_scores,
    )


@torch.library.register_fake(_segmented_masked_knn)
def _segmented_masked_knn_fake(
    coordinates: Tensor,
    mask: Tensor,
    offsets: Tensor,
    batch_indices: Tensor,
    num_neighbors: int,
    eps: float,
) -> tuple[Tensor, Tensor, Tensor]:
    del mask, offsets, batch_indices, eps
    shape = (coordinates.shape[0], num_neighbors)
    return (
        torch.empty(shape, device=coordinates.device, dtype=coordinates.dtype),
        torch.empty(shape, device=coordinates.device, dtype=torch.long),
        torch.empty(shape, device=coordinates.device, dtype=torch.bool),
    )


def _segmented_masked_knn_setup_context(
    ctx,
    inputs: tuple[Tensor, Tensor, Tensor, Tensor, int, float],
    output: tuple[Tensor, Tensor, Tensor],
) -> None:
    coordinates, _mask, offsets, batch_indices, num_neighbors, eps = inputs
    _distances, local_indices, valid = output
    ctx.mark_non_differentiable(local_indices, valid)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(coordinates, offsets, batch_indices, local_indices, valid)
    ctx.num_neighbors = num_neighbors
    ctx.eps = eps


def _selected_distances_vjp(
    upstream: Tensor,
    coordinates: Tensor,
    offsets: Tensor,
    batch_indices: Tensor,
    local_indices: Tensor,
    valid: Tensor,
    eps: float,
) -> Tensor:
    with native_autograd():
        leaf = (
            coordinates.detach().requires_grad_() if not coordinates.requires_grad else coordinates.view_as(coordinates)
        )
        sample_starts = (
            offsets.resolve_neg().to(torch.int64).index_select(0, batch_indices.resolve_neg().to(torch.int64))
        )
        active_edges = valid.resolve_neg()
        safe_targets = torch.where(active_edges, sample_starts.unsqueeze(1) + local_indices.resolve_neg(), 0)
        points = leaf.float()
        targets = points.index_select(0, safe_targets.reshape(-1)).reshape(*safe_targets.shape, 3)
        delta = torch.where(active_edges.unsqueeze(-1), points.unsqueeze(1) - targets, 0.0)
        raw_sq = delta.square().sum(dim=-1)
        smoothed_sq = raw_sq.clamp_max(torch.finfo(torch.float32).max) + eps
        positive = active_edges & (raw_sq < float("inf")) & (smoothed_sq > 0.0)
        distances = torch.where(positive, smoothed_sq.masked_fill(~positive, 1.0).sqrt(), 0.0).to(leaf.dtype)
        if not distances.requires_grad:
            return torch.zeros_like(coordinates)
        (grad_coordinates,) = torch.autograd.grad(
            distances,
            leaf,
            upstream,
            create_graph=torch.is_grad_enabled(),
            allow_unused=True,
            materialize_grads=True,
        )
    return grad_coordinates


def _segmented_masked_knn_autograd_backward(
    ctx,
    upstream: Tensor | None,
    grad_local_indices: Tensor | None,
    grad_valid: Tensor | None,
) -> tuple[Tensor | None, None, None, None, None, None]:
    del grad_local_indices, grad_valid
    if not ctx.needs_input_grad[0] or upstream is None:
        return None, None, None, None, None, None
    coordinates, offsets, batch_indices, local_indices, valid = ctx.saved_tensors
    if torch.is_grad_enabled() or forward_mode_active(upstream):
        grad_coordinates = _selected_distances_vjp(
            upstream,
            coordinates,
            offsets,
            batch_indices,
            local_indices,
            valid,
            ctx.eps,
        )
        return grad_coordinates, None, None, None, None, None
    grad_coordinates = _segmented_masked_knn_adjoint(
        upstream,
        coordinates,
        offsets,
        batch_indices,
        local_indices,
        valid,
        ctx.num_neighbors,
        ctx.eps,
    )
    return grad_coordinates, None, None, None, None, None


torch.library.register_autograd(
    _segmented_masked_knn,
    _segmented_masked_knn_autograd_backward,
    setup_context=_segmented_masked_knn_setup_context,
)


@torch.library.custom_op(
    "oops::_segmented_masked_knn_adjoint",
    mutates_args=(),
    device_types="cuda",
)
def _segmented_masked_knn_adjoint(
    upstream: Tensor,
    coordinates: Tensor,
    offsets: Tensor,
    batch_indices: Tensor,
    local_indices: Tensor,
    valid: Tensor,
    num_neighbors: int,
    eps: float,
) -> Tensor:
    if upstream.numel() == 0:
        return torch.zeros_like(coordinates)
    with cuda_device_context(coordinates.device):
        coordinates = coordinates.resolve_neg().contiguous()
        offsets = offsets.resolve_neg().contiguous()
        batch_indices = batch_indices.resolve_neg().contiguous()
        local_indices = local_indices.resolve_neg().contiguous()
        valid = valid.resolve_neg().contiguous()
        return _backward(
            upstream,
            coordinates,
            offsets,
            batch_indices,
            local_indices,
            valid,
            num_neighbors,
            eps,
        )


@torch.library.register_fake(_segmented_masked_knn_adjoint)
def _segmented_masked_knn_adjoint_fake(
    upstream: Tensor,
    coordinates: Tensor,
    offsets: Tensor,
    batch_indices: Tensor,
    local_indices: Tensor,
    valid: Tensor,
    num_neighbors: int,
    eps: float,
) -> Tensor:
    del upstream, offsets, batch_indices, local_indices, valid, num_neighbors, eps
    return torch.empty_like(coordinates)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
_NEGATIVE_DISPATCH.impl("_segmented_masked_knn", torch.library.fallthrough_kernel)
_NEGATIVE_DISPATCH.impl("_segmented_masked_knn_adjoint", torch.library.fallthrough_kernel)
