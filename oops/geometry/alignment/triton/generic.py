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

import struct

import torch
from torch import Tensor

from oops.runtime import cuda_device_caps, cuda_device_context, resolve_neg_preserving_broadcast, unsupported
from oops.runtime.cuda import launch_program_tiles

from . import kernel
from .profiles import resolve_schedule
from .schedule import AffineGapAlignmentProblem


def _gap_ieee_words(gap: float) -> tuple[int, int, int]:
    gap_float32_bits = struct.unpack("<i", struct.pack("<f", gap))[0]
    gap_float64_low, gap_float64_high = struct.unpack("<ii", struct.pack("<d", gap))
    return gap_float32_bits, gap_float64_low, gap_float64_high


def _run_forward(
    similarity: Tensor,
    predicted_length: Tensor,
    reference_length: Tensor,
    gap: float,
) -> Tensor:
    device = similarity.device
    if torch.version.cuda is None or torch.cuda.get_device_capability(device)[0] < 8:
        raise unsupported("affine_gap_alignment", "requires NVIDIA CUDA compute capability 8.0 or newer")

    predicted_size, reference_size = similarity.shape[-2:]
    batches = predicted_length.numel()
    output_shape = (*similarity.shape[:-2], reference_size)
    if not (batches and predicted_size and reference_size):
        return torch.full(output_shape, -1, dtype=torch.int64, device=device)

    with cuda_device_context(device):
        mapping = torch.empty((batches, reference_size), dtype=torch.int64, device=device)
        _trace_alignment(similarity, predicted_length, reference_length, gap, mapping)
    return mapping.reshape(output_shape)


def _trace_alignment(
    similarity: Tensor,
    predicted_length: Tensor,
    reference_length: Tensor,
    gap: float,
    mapping: Tensor,
) -> None:
    predicted_length = resolve_neg_preserving_broadcast(predicted_length)
    reference_length = resolve_neg_preserving_broadcast(reference_length)
    batches = predicted_length.numel()
    predicted_size, reference_size = similarity.shape[-2:]
    work_dtype = similarity.dtype
    double = work_dtype is torch.float64
    negate_similarity = similarity.is_neg()
    batch_shape = tuple(predicted_length.shape)
    length_strides = (predicted_length.stride(), reference_length.stride())
    similarity_strides = similarity.stride()
    gap_float32_bits, gap_float64_low, gap_float64_high = _gap_ieee_words(gap)

    target = cuda_device_caps(similarity.device)
    problem = AffineGapAlignmentProblem(
        batches=batches,
        predicted_size=predicted_size,
        reference_size=reference_size,
        work_dtype=work_dtype,
    )
    schedule = resolve_schedule(target)
    plan = schedule.resolve(problem, target=target)
    config = plan.config

    batch_capacity = plan.batch_capacity
    words_per_row = plan.words_per_row
    row_blocks = plan.row_blocks
    edge_stride = plan.edge_stride
    programs_per_batch = plan.programs_per_batch

    routes = torch.empty((batch_capacity, predicted_size, words_per_row), dtype=torch.int32, device=similarity.device)
    if row_blocks > 1:
        edge_scores = torch.empty(
            (batch_capacity, programs_per_batch, 2, edge_stride),
            dtype=work_dtype,
            device=similarity.device,
        )
    else:
        edge_scores = similarity
    if programs_per_batch > 1:
        progress = torch.empty((batch_capacity, programs_per_batch), dtype=torch.int32, device=similarity.device)
    else:
        progress = routes

    for batch_start in range(0, batches, batch_capacity):
        batch_stop = min(batch_start + batch_capacity, batches)
        chunk_batches = batch_stop - batch_start
        if programs_per_batch > 1:
            progress[:chunk_batches].zero_()
        launch_program_tiles(
            kernel._fill_routes,
            chunk_batches * programs_per_batch,
            similarity,
            predicted_length,
            reference_length,
            routes,
            edge_scores,
            progress,
            predicted_size,
            reference_size,
            words_per_row,
            edge_stride,
            programs_per_batch,
            batch_start,
            gap_float32_bits,
            gap_float64_low,
            gap_float64_high,
            batch_shape,
            length_strides,
            similarity_strides,
            double,
            negate_similarity,
            config.block_rows,
            config.block_columns,
            num_warps=config.fill_num_warps,
            enable_fp_fusion=False,
        )
        launch_program_tiles(
            kernel._trace_routes,
            chunk_batches,
            routes,
            predicted_length,
            reference_length,
            mapping[batch_start:batch_stop],
            predicted_size,
            reference_size,
            words_per_row,
            batch_start,
            batch_shape,
            length_strides,
            config.block_rows,
            num_warps=config.trace_num_warps,
        )
