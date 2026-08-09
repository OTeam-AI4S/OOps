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
import triton
import triton.language as tl
from torch import Tensor

from oops.core._math import _ceil_div, _next_power_of_two
from oops.runtime import CUDA_MAX_GRID_X, cuda_device_context, is_tracing

_CSR_WORKSPACE_BYTES = 16 << 20
_MAX_CSR_PARTITIONS = 64
_CSR_EDGE_BLOCK = 64
_MASK_COL_BLOCK = 256
_MASK_SCAN_BLOCK = 1024


@triton.jit
def _pack_pair_columns(
    first_ptr,
    second_ptr,
    out_ptr,
    count,
    first_stride,
    second_stride,
    first_neg: tl.constexpr,
    second_neg: tl.constexpr,
    block: tl.constexpr,
):
    lanes = tl.arange(0, block).to(tl.int64)
    limit = tl.cast(count, tl.int64)
    for tile in range(tl.program_id(0).to(tl.int64), tl.cdiv(limit, block), tl.num_programs(0).to(tl.int64)):
        idx = tile * block + lanes
        active = idx < limit
        first = tl.load(first_ptr + idx * first_stride, mask=active, other=0)
        second = tl.load(second_ptr + idx * second_stride, mask=active, other=0)
        if first_neg:
            first = -first
        if second_neg:
            second = -second
        tl.store(out_ptr + idx * 2, first, mask=active)
        tl.store(out_ptr + idx * 2 + 1, second, mask=active)


@triton.jit
def _count_mask_rows(
    mask_ptr,
    row_counts_ptr,
    atoms,
    row_stride,
    col_stride,
    block_cols: tl.constexpr,
):
    cols = tl.arange(0, block_cols).to(tl.int64)
    limit = tl.cast(atoms, tl.int64)
    for row in range(tl.program_id(0).to(tl.int64), limit, tl.num_programs(0).to(tl.int64)):
        total = tl.full((), 0, tl.int64)
        row_base = row * row_stride
        for c_start in range(0, limit, block_cols):
            c = c_start + cols
            in_bounds = c < limit
            val = tl.load(mask_ptr + row_base + c * col_stride, mask=in_bounds, other=False) != 0
            total += tl.sum((in_bounds & val).to(tl.int64), axis=0)
        tl.store(row_counts_ptr + row, total)


@triton.jit
def _scan_mask_row_counts(
    row_counts_ptr,
    row_offsets_ptr,
    atoms,
    block_rows: tl.constexpr,
):
    lanes = tl.arange(0, block_rows).to(tl.int64)
    limit = tl.cast(atoms, tl.int64)
    running = tl.full((), 0, tl.int64)
    for start in range(0, limit, block_rows):
        rows = start + lanes
        active = rows < limit
        counts = tl.load(row_counts_ptr + rows, mask=active, other=0).to(tl.int64)
        excl = running + tl.cumsum(counts, axis=0) - counts
        tl.store(row_offsets_ptr + rows, excl, mask=active)
        running += tl.sum(counts, axis=0)
    tl.store(row_offsets_ptr + limit, running)


@triton.jit
def _scatter_mask_pairs(
    mask_ptr,
    row_offsets_ptr,
    out_ptr,
    atoms,
    row_stride,
    col_stride,
    block_cols: tl.constexpr,
):
    cols = tl.arange(0, block_cols).to(tl.int64)
    limit = tl.cast(atoms, tl.int64)
    for row in range(tl.program_id(0).to(tl.int64), limit, tl.num_programs(0).to(tl.int64)):
        cursor = tl.load(row_offsets_ptr + row).to(tl.int64)
        row_base = row * row_stride
        for c_start in range(0, limit, block_cols):
            c = c_start + cols
            in_bounds = c < limit
            val = tl.load(mask_ptr + row_base + c * col_stride, mask=in_bounds, other=False) != 0
            selected = in_bounds & val
            flags = selected.to(tl.int64)
            local_offset = tl.cumsum(flags, axis=0) - flags
            slot = (cursor + local_offset) * 2
            tl.store(out_ptr + slot, row, mask=selected)
            tl.store(out_ptr + slot + 1, c, mask=selected)
            cursor += tl.sum(flags, axis=0)


@triton.jit
def _pair_csr_histogram(
    pair_indices_ptr,
    hist_ptr,
    total_edges,
    atoms,
    partitions: tl.constexpr,
    edge_block: tl.constexpr,
    zero_block: tl.constexpr,
):
    part = tl.program_id(0).to(tl.int64)
    atom_limit = tl.cast(atoms, tl.int64)
    edge_limit = tl.cast(total_edges, tl.int64)
    part_hist = hist_ptr + part * atom_limit

    zero_lanes = tl.arange(0, zero_block).to(tl.int64)
    for a_start in range(0, atom_limit, zero_block):
        a = a_start + zero_lanes
        tl.store(part_hist + a, 0, mask=a < atom_limit)
    tl.debug_barrier()

    chunk = tl.cdiv(edge_limit, partitions)
    e_begin = tl.minimum(part * chunk, edge_limit)
    e_end = tl.minimum((part + 1) * chunk, edge_limit)
    lanes = tl.arange(0, edge_block).to(tl.int64)
    for start in range(e_begin, e_end, edge_block):
        e = start + lanes
        valid = e < e_end
        raw = tl.load(pair_indices_ptr + e, mask=valid, other=0).to(tl.int64)
        atom = tl.minimum(tl.maximum(raw, 0), atom_limit - 1)
        match = valid[:, None] & valid[None, :] & (atom[:, None] == atom[None, :])
        earlier = tl.sum((match & (lanes[:, None] > lanes[None, :])).to(tl.int32), axis=1)
        leader = valid & (earlier == 0)
        count = tl.sum(match.to(tl.int32), axis=1)
        prev = tl.load(part_hist + atom, mask=leader, other=0)
        tl.store(part_hist + atom, prev + count, mask=leader)
        tl.debug_barrier()


@triton.jit
def _pair_csr_scan(
    hist_ptr,
    boundaries_ptr,
    atoms,
    partitions: tl.constexpr,
    block_g: tl.constexpr,
    block_a: tl.constexpr,
    wide_index: tl.constexpr,
):
    index_ty: tl.constexpr = tl.int64 if wide_index else tl.int32
    atom_limit = tl.cast(atoms, tl.int64)
    g_lanes = tl.arange(0, block_g).to(tl.int64)
    a_lanes = tl.arange(0, block_a).to(tl.int64)
    running = tl.full((), 0, index_ty)
    for a_start in range(0, atom_limit, block_a):
        a = a_start + a_lanes
        a_live = a < atom_limit
        active = (g_lanes[:, None] < partitions) & a_live[None, :]
        offsets = g_lanes[:, None] * atom_limit + a[None, :]
        counts = tl.load(hist_ptr + offsets, mask=active, other=0).to(index_ty)
        col_totals = tl.sum(counts, axis=0)
        col_excl = running + tl.cumsum(col_totals, axis=0) - col_totals
        tl.store(boundaries_ptr + a, col_excl, mask=a_live)
        g_excl = col_excl[None, :] + tl.cumsum(counts, axis=0) - counts
        tl.store(hist_ptr + offsets, g_excl, mask=active)
        running += tl.sum(col_totals, axis=0)
    tl.store(boundaries_ptr + atom_limit, running)


@triton.jit
def _pair_csr_scatter(
    pair_indices_ptr,
    offsets_ptr,
    order_ptr,
    total_edges,
    atoms,
    partitions: tl.constexpr,
    edge_block: tl.constexpr,
    wide_index: tl.constexpr,
):
    index_ty: tl.constexpr = tl.int64 if wide_index else tl.int32
    part = tl.program_id(0).to(tl.int64)
    atom_limit = tl.cast(atoms, tl.int64)
    edge_limit = tl.cast(total_edges, tl.int64)
    part_offsets = offsets_ptr + part * atom_limit

    chunk = tl.cdiv(edge_limit, partitions)
    e_begin = tl.minimum(part * chunk, edge_limit)
    e_end = tl.minimum((part + 1) * chunk, edge_limit)
    lanes = tl.arange(0, edge_block).to(tl.int64)
    for start in range(e_begin, e_end, edge_block):
        e = start + lanes
        valid = e < e_end
        raw = tl.load(pair_indices_ptr + e, mask=valid, other=0).to(tl.int64)
        atom = tl.minimum(tl.maximum(raw, 0), atom_limit - 1)
        match = valid[:, None] & valid[None, :] & (atom[:, None] == atom[None, :])
        rank = tl.sum((match & (lanes[:, None] > lanes[None, :])).to(index_ty), axis=1)
        count = tl.sum(match.to(index_ty), axis=1)
        base = tl.load(part_offsets + atom, mask=valid, other=0).to(index_ty)
        tl.debug_barrier()
        tl.store(order_ptr + base + rank, e.to(index_ty), mask=valid)
        tl.store(part_offsets + atom, base + count, mask=valid & (rank == 0))
        tl.debug_barrier()


def pack_pair_indices_cuda(first: Tensor, second: Tensor) -> Tensor:
    dtype = torch.promote_types(first.dtype, second.dtype)
    count = first.numel()
    out = torch.empty((count, 2), device=first.device, dtype=dtype)
    if count == 0:
        return out
    block = 256
    programs = min(_ceil_div(count, block), CUDA_MAX_GRID_X)
    with cuda_device_context(first.device):
        _pack_pair_columns[(programs,)](
            first,
            second,
            out,
            count,
            first.stride(0),
            second.stride(0),
            first.is_neg(),
            second.is_neg(),
            block,
            num_warps=4,
        )
    return out


def count_mask_pairs_cuda(mask: Tensor) -> int:
    atoms = int(mask.shape[0])
    if atoms == 0:
        return 0
    mask = mask.resolve_neg()
    device = mask.device
    row_counts = torch.empty((atoms,), device=device, dtype=torch.int64)
    row_offsets = torch.empty((atoms + 1,), device=device, dtype=torch.int64)
    programs = min(atoms, 4096)
    with cuda_device_context(device):
        _count_mask_rows[(programs,)](
            mask,
            row_counts,
            atoms,
            mask.stride(0),
            mask.stride(1),
            _MASK_COL_BLOCK,
            num_warps=4,
        )
        _scan_mask_row_counts[(1,)](
            row_counts,
            row_offsets,
            atoms,
            _MASK_SCAN_BLOCK,
            num_warps=8,
        )
    return int(row_offsets[atoms].item())


def extract_mask_pairs_cuda(mask: Tensor) -> Tensor:
    atoms = int(mask.shape[0])
    device = mask.device
    if atoms == 0:
        return torch.empty((0,), device=device, dtype=torch.int64)
    mask = mask.resolve_neg()
    row_counts = torch.empty((atoms,), device=device, dtype=torch.int64)
    row_offsets = torch.empty((atoms + 1,), device=device, dtype=torch.int64)
    programs = min(atoms, 4096)
    with cuda_device_context(device):
        _count_mask_rows[(programs,)](
            mask,
            row_counts,
            atoms,
            mask.stride(0),
            mask.stride(1),
            _MASK_COL_BLOCK,
            num_warps=4,
        )
        _scan_mask_row_counts[(1,)](
            row_counts,
            row_offsets,
            atoms,
            _MASK_SCAN_BLOCK,
            num_warps=8,
        )
        total_pairs = int(row_offsets[atoms].item())
        out = torch.empty((2 * total_pairs,), device=device, dtype=torch.int64)
        _scatter_mask_pairs[(programs,)](
            mask,
            row_offsets,
            out,
            atoms,
            mask.stride(0),
            mask.stride(1),
            _MASK_COL_BLOCK,
            num_warps=4,
        )
    return out


@torch.library.custom_op("oops::_smooth_lddt_pair_indices_cuda", mutates_args=(), device_types="cuda")
def _smooth_lddt_pair_indices_cuda(mask: Tensor) -> Tensor:
    return extract_mask_pairs_cuda(mask)


@_smooth_lddt_pair_indices_cuda.register_fake
def _smooth_lddt_pair_indices_cuda_fake(mask: Tensor) -> Tensor:
    if mask.shape[0] == 0:
        return torch.empty((0,), device=mask.device, dtype=torch.int64)
    ctx = torch.library.get_ctx()
    pairs = ctx.new_dynamic_size()
    return torch.empty((2 * pairs,), device=mask.device, dtype=torch.int64)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
_NEGATIVE_DISPATCH.impl("_smooth_lddt_pair_indices_cuda", torch.library.fallthrough_kernel)


def triton_smooth_lddt_pair_indices(mask: Tensor) -> Tensor:
    if is_tracing(mask):
        return _smooth_lddt_pair_indices_cuda(mask)
    return extract_mask_pairs_cuda(mask)


def invert_pair_list_cuda(
    pair_indices: Tensor,
    atoms: int,
    index_dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    r"""Return pair-end order and atom-row boundaries, stably sorted by atom in pure Triton."""
    device = pair_indices.device
    total_edges = int(pair_indices.numel())
    max_parts_by_mem = max(1, _CSR_WORKSPACE_BYTES // max(1, atoms * index_dtype.itemsize))
    max_parts_by_edges = max(1, _ceil_div(total_edges, _CSR_EDGE_BLOCK))
    raw_parts = min(_MAX_CSR_PARTITIONS, max_parts_by_mem, max_parts_by_edges)
    partitions = 1 << (raw_parts.bit_length() - 1)
    block_g = _next_power_of_two(partitions)
    block_a = max(16, 1024 // block_g)
    wide_index = index_dtype is torch.int64

    hist = torch.empty((partitions, atoms), device=device, dtype=index_dtype)
    boundaries = torch.empty((atoms + 1,), device=device, dtype=index_dtype)
    order = torch.empty((total_edges,), device=device, dtype=index_dtype)
    with cuda_device_context(device):
        _pair_csr_histogram[(partitions,)](
            pair_indices,
            hist,
            total_edges,
            atoms,
            partitions,
            _CSR_EDGE_BLOCK,
            512,
            num_warps=2,
        )
        _pair_csr_scan[(1,)](
            hist,
            boundaries,
            atoms,
            partitions,
            block_g,
            block_a,
            wide_index,
            num_warps=4,
        )
        _pair_csr_scatter[(partitions,)](
            pair_indices,
            hist,
            order,
            total_edges,
            atoms,
            partitions,
            _CSR_EDGE_BLOCK,
            wide_index,
            num_warps=2,
        )
    return order, boundaries
