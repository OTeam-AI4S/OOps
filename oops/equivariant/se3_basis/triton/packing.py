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

from functools import lru_cache

import torch
import triton
from torch import Tensor

from oops.runtime import CUDA_MAX_GRID_X, resolve_neg_preserving_broadcast
from oops.runtime.capture import copy_captured_metadata

from ..layout import _adjoint_coefficients, _basis_coefficients, _basis_frequency_offset
from .kernel import _pack_adjoint, _pack_basis
from .schedule import SE3BasisConfig

_OUTPUTS_PER_LAUNCH = 8


def _captured_coefficients(
    indices: tuple[int, ...],
    values: tuple[float, ...],
    work_dtype: torch.dtype,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    size = len(indices)
    index_words64 = triton.cdiv(size, 2)
    index_stride64 = triton.cdiv(index_words64, 2) * 2
    coeff_words64 = size if work_dtype == torch.float64 else triton.cdiv(size, 2)
    payload64 = torch.zeros(index_stride64 + coeff_words64, device="cpu", dtype=torch.int64)
    payload64[:index_words64].view(torch.int32)[:size].copy_(torch.tensor(indices, device="cpu", dtype=torch.int32))
    if work_dtype == torch.float64:
        payload64[index_stride64 : index_stride64 + size].view(torch.float64).copy_(
            torch.tensor(values, device="cpu", dtype=torch.float64)
        )
    else:
        payload64[index_stride64 : index_stride64 + coeff_words64].view(torch.float32)[:size].copy_(
            torch.tensor(values, device="cpu", dtype=torch.float32)
        )
    table64 = copy_captured_metadata(payload64, device)
    device_indices = table64[:index_words64].view(torch.int32)[:size]
    if work_dtype == torch.float64:
        device_values = table64[index_stride64 : index_stride64 + size].view(torch.float64)
    else:
        device_values = table64[index_stride64 : index_stride64 + coeff_words64].view(torch.float32)[:size]
    return device_indices, device_values


@lru_cache(maxsize=64)
@torch.inference_mode(False)
@torch.no_grad()
def _device_coefficients(
    max_degree: int,
    work_dtype: torch.dtype,
    device: torch.device,
) -> tuple[Tensor, Tensor, torch.cuda.Stream]:
    _, indices, values, _ = _basis_coefficients(max_degree)
    return (
        torch.tensor(indices, device=device, dtype=torch.int32),
        torch.tensor(values, device=device, dtype=work_dtype),
        torch.cuda.current_stream(device),
    )


def _tiles_per_output(sizes: list[int], block_cells: int) -> tuple[int, ...]:
    starts = [0]
    for cells in sizes:
        starts.append(starts[-1] + triton.cdiv(cells, block_cells))
    return tuple(starts)


def _launch_pack_basis(
    harmonics: Tensor,
    outputs: list[Tensor],
    degree: int,
    padded: bool,
    fully_fused: bool,
    config: SE3BasisConfig,
) -> None:
    offsets, host_indices, host_values, terms = _basis_coefficients(degree)
    double = harmonics.dtype == torch.float64
    work_dtype = torch.float64 if double else torch.float32
    if torch.cuda.is_current_stream_capturing():
        indices, values = _captured_coefficients(host_indices, host_values, work_dtype, harmonics.device)
    else:
        indices, values, creator = _device_coefficients(degree, work_dtype, harmonics.device)
        stream = torch.cuda.current_stream(harmonics.device)
        if stream != creator:
            indices.record_stream(stream)
            values.record_stream(stream)
    bands = degree + 1
    pair_count = bands * bands
    full_factors = sum(_basis_frequency_offset(d, bands) for d in range(bands))
    edge_count = harmonics.shape[0]
    placements, buffers, sizes = [], [], []
    for incoming in range(bands):
        for outgoing in range(bands):
            pair = incoming * bands + outgoing
            ids = pair, pair_count + outgoing, pair_count + bands + incoming, len(outputs) - 1
            placements.append((incoming, outgoing, offsets[pair]))
            buffers.append(tuple(outputs[i] for i in ids))
            sizes.append((2 * incoming + 1) * (2 * min(incoming, outgoing) + 1) * (2 * outgoing + 1))
    torch._foreach_zero_(outputs)
    block_edges = config.block_edges
    block_cells = config.block_cells
    edge_tiles = triton.cdiv(edge_count, block_edges)
    for start in range(0, len(placements), _OUTPUTS_PER_LAUNCH):
        stop = start + _OUTPUTS_PER_LAUNCH
        tile_offsets = _tiles_per_output(sizes[start:stop], block_cells)
        tasks = tile_offsets[-1] * edge_tiles
        grid = (min(tasks, CUDA_MAX_GRID_X),)
        _pack_basis[grid](
            harmonics,
            indices,
            values,
            tuple(buffers[start:stop]),
            edge_count,
            edge_tiles,
            tasks,
            tuple(placements[start:stop]),
            tile_offsets,
            degree,
            int(padded),
            fully_fused,
            full_factors,
            terms,
            BLOCK_EDGES=block_edges,
            BLOCK_CELLS=block_cells,
            DOUBLE=double,
            num_warps=config.num_warps,
        )


@lru_cache(maxsize=64)
@torch.inference_mode(False)
@torch.no_grad()
def _device_adjoint(
    max_degree: int,
    work_dtype: torch.dtype,
    device: torch.device,
) -> tuple[Tensor, Tensor, torch.cuda.Stream]:
    _, indices, values = _adjoint_coefficients(max_degree)
    return (
        torch.tensor(indices, device=device, dtype=torch.int32),
        torch.tensor(values, device=device, dtype=work_dtype),
        torch.cuda.current_stream(device),
    )


def _harmonic_cotangents(
    gradients: list[Tensor | None],
    positions: Tensor,
    degree: int,
    fully_fused: bool,
    edge_shape: tuple[int, ...],
    config: SE3BasisConfig,
) -> Tensor:
    metadata, host_indices, host_values = _adjoint_coefficients(degree)
    double = positions.dtype == torch.float64
    work_dtype = torch.float64 if double else torch.float32
    if torch.cuda.is_current_stream_capturing():
        indices, values = _captured_coefficients(host_indices, host_values, work_dtype, positions.device)
    else:
        indices, values, creator = _device_adjoint(degree, work_dtype, positions.device)
        stream = torch.cuda.current_stream(positions.device)
        if stream != creator:
            indices.record_stream(stream)
            values.record_stream(stream)
    bands = degree + 1
    pair_count = bands * bands
    edge_count = positions.numel() // 3
    harmonic_width = (2 * degree + 1) ** 2
    declared = [g is not None for g in gradients]
    parts = [resolve_neg_preserving_broadcast(g) if g is not None else positions for g in gradients]
    placements, upstream, strides = [], [], []
    for incoming in range(bands):
        for outgoing in range(bands):
            pair = incoming * bands + outgoing
            ids = pair, pair_count + outgoing, pair_count + bands + incoming, len(parts) - 1
            presence = sum(1 << j for j, i in enumerate(ids) if declared[i] and (j < 3 or fully_fused))
            if not presence:
                continue
            placements.append((incoming, outgoing, *metadata[pair], presence))
            upstream.append(tuple(parts[i] for i in ids))
            strides.append(tuple(parts[i].stride() if presence & (1 << j) else (0, 0, 0, 0) for j, i in enumerate(ids)))
    if not placements:
        return torch.zeros((edge_count, harmonic_width), dtype=work_dtype, device=positions.device)
    gradient = torch.empty((edge_count, harmonic_width), dtype=work_dtype, device=positions.device)
    block_edges = config.grad_block_edges
    block_harmonics = config.block_cells
    tasks = triton.cdiv(edge_count, block_edges) * triton.cdiv(harmonic_width, block_harmonics)
    grid = (min(tasks, CUDA_MAX_GRID_X),)
    for start in range(0, len(placements), _OUTPUTS_PER_LAUNCH):
        stop = start + _OUTPUTS_PER_LAUNCH
        _pack_adjoint[grid](
            gradient,
            indices,
            values,
            tuple(upstream[start:stop]),
            tuple(strides[start:stop]),
            edge_count,
            tasks,
            tuple(placements[start:stop]),
            edge_shape,
            degree,
            FIRST_BATCH=(start == 0),
            BLOCK_EDGES=block_edges,
            BLOCK_HARMONICS=block_harmonics,
            DOUBLE=double,
            num_warps=config.num_warps,
        )
    return gradient
