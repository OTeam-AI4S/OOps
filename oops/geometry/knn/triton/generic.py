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
from triton.runtime.jit import JITFunction

from oops.core import TargetDescriptor
from oops.runtime import (
    cuda_device_context,
    is_tracing,
    tensors_share_device,
)

from . import kernel
from .profiles import MASKED_KNN
from .schedule import MaskedKnnProblem

_PACKED_SAMPLE_POINTS = 1 << 32


def supports_segmented_masked_knn(
    coordinates: Tensor,
    mask: Tensor,
    offsets: Tensor,
    batch_indices: Tensor,
    num_neighbors: int,
) -> bool:
    supported = (
        offsets.is_cuda
        and tensors_share_device(coordinates, mask, offsets, batch_indices)
        and offsets.dtype is torch.int64
        and batch_indices.dtype in (torch.int32, torch.int64)
        and coordinates.dim() == 2
        and coordinates.shape[1] == 3
        and mask.dim() == 1
        and offsets.dim() == 1
        and offsets.shape[0] > 0
        and batch_indices.dim() == 1
        and coordinates.is_contiguous()
        and mask.is_contiguous()
        and offsets.is_contiguous()
        and batch_indices.is_contiguous()
    )
    if not supported:
        return False
    if is_tracing(coordinates):
        torch._check(mask.shape[0] == coordinates.shape[0])
        torch._check(batch_indices.shape[0] == coordinates.shape[0])
    elif mask.shape[0] != coordinates.shape[0] or batch_indices.shape[0] != coordinates.shape[0]:
        return False
    return MASKED_KNN.supports(_problem(coordinates, offsets, num_neighbors))


def _problem(coordinates: Tensor, offsets: Tensor, num_neighbors: int) -> MaskedKnnProblem:
    return MaskedKnnProblem(
        total_points=coordinates.shape[0],
        num_samples=offsets.shape[0] - 1,
        num_neighbors=num_neighbors,
        dtype=coordinates.dtype,
    )


def _run_segmented_masked_knn(
    coordinates: Tensor,
    mask: Tensor,
    offsets: Tensor,
    batch_indices: Tensor,
    num_neighbors: int,
    eps: float,
    target: TargetDescriptor,
    *,
    score_merge: JITFunction,
) -> tuple[Tensor, Tensor, Tensor]:
    with cuda_device_context(coordinates.device):
        coordinates = coordinates.resolve_neg().contiguous()
        mask = mask.resolve_neg().contiguous()
        offsets = offsets.resolve_neg().contiguous()
        batch_indices = batch_indices.resolve_neg().contiguous()
        problem = _problem(coordinates, offsets, num_neighbors)
        plan = MASKED_KNN.resolve(problem, target=target)
        output_shape = (problem.total_points, problem.num_neighbors)
        distances = torch.empty(output_shape, device=coordinates.device, dtype=coordinates.dtype)
        local_indices = torch.empty(output_shape, device=coordinates.device, dtype=torch.long)
        valid = torch.empty(output_shape, device=coordinates.device, dtype=torch.bool)
        if plan.grid is None:
            return distances, local_indices, valid
        kernel._segmented_masked_knn_forward[plan.grid](
            coordinates,
            mask,
            offsets,
            batch_indices,
            distances,
            local_indices,
            valid,
            eps,
            problem.total_points,
            PACKED_POINTS=_PACKED_SAMPLE_POINTS,
            NUM_NEIGHBORS=problem.num_neighbors,
            TOPK=plan.topk,
            BLOCK_KEY=plan.config.block_key,
            SCORE_MERGE=score_merge,
            LOG_TOPK=plan.topk.bit_length() - 1,
            LOG_KEY=plan.config.block_key.bit_length() - 1,
            num_warps=plan.config.num_warps,
            enable_reflect_ftz=False,
        )
        return distances, local_indices, valid
