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

from oops.core._math import _ceil_div
from oops.core.triton import paged_program_id
from oops.runtime import INT32_MAX
from oops.runtime.cuda import launch_program_tiles


@triton.jit
def _global_token_key(
    Mapping,
    source,
    active,
    tokens,
    metadata,
    CLAMP_KEYS: tl.constexpr = True,
    ROW_STRIDE: tl.constexpr = 0,
    ITEM_STRIDE: tl.constexpr = 1,
    row=0,
):
    if ROW_STRIDE == 0 and ITEM_STRIDE == 1:
        address = source
    else:
        address = tl.cast(row, tl.int64) * ROW_STRIDE + source * ITEM_STRIDE
    local = tl.load(Mapping + address, active, 0).to(tl.int64)
    if metadata is None:
        if CLAMP_KEYS:
            return tl.minimum(tl.maximum(local, 0), tokens - 1)
        else:
            return local
    else:
        atom_offsets, token_offsets, samples, depth = metadata
        low = tl.full(source.shape, 0, tl.int64)
        high = tl.full(source.shape, samples, tl.int64)
        for _ in range(depth):
            search = active & (low < high)
            mid = low + (high - low) // 2
            end = tl.load(atom_offsets + mid + 1, search, 0)
            right = search & (end <= source)
            low = tl.where(right, mid + 1, low)
            high = tl.where(search & ~right, mid, high)
        start = tl.load(token_offsets + low, active, 0)
        end = tl.load(token_offsets + low + 1, active, 0)
        return start + tl.minimum(tl.maximum(local, 0), end - start - 1)


@triton.jit
def radix_digit_counts(
    RawKeys,
    PriorKeys,
    Counts,
    metadata,
    atoms: tl.constexpr,
    tokens: tl.constexpr,
    shift: tl.constexpr,
    radix: tl.constexpr,
    block_atoms: tl.constexpr,
    tiles: tl.constexpr,
    first_pass: tl.constexpr,
    clamp_keys: tl.constexpr,
    raw_row_stride: tl.constexpr,
    raw_item_stride: tl.constexpr,
    program_start=None,
):
    program = paged_program_id(program_start)
    tile = program % tiles
    row = program // tiles
    position = tile.to(tl.int64) * block_atoms + tl.arange(0, block_atoms)
    active = position < atoms
    if first_pass:
        key = _global_token_key(
            RawKeys,
            position,
            active,
            tokens,
            metadata,
            CLAMP_KEYS=clamp_keys,
            ROW_STRIDE=raw_row_stride,
            ITEM_STRIDE=raw_item_stride,
            row=row,
        )
    else:
        key = tl.load(PriorKeys + row * atoms + position, active, 0).to(tl.int64)
    digit = ((key >> shift) & (radix - 1)).to(tl.int32)
    counts = tl.histogram(digit, radix, mask=active)
    tl.store(Counts + (row * tiles + tile) * radix + tl.arange(0, radix), counts)


@triton.jit
def radix_scan_counts(
    Counts,
    Total,
    radix: tl.constexpr,
    tiles: tl.constexpr,
    block_digits: tl.constexpr,
    block_tiles: tl.constexpr,
    program_start=None,
):
    program = paged_program_id(program_start)
    digit_blocks: tl.constexpr = radix // block_digits
    row = program // digit_blocks
    digit = program % digit_blocks * block_digits + tl.arange(0, block_digits)
    carry = tl.full((block_digits,), 0, Counts.dtype.element_ty)
    tile_lanes = tl.arange(0, block_tiles)
    for first_tile in tl.range(0, tiles, block_tiles):
        tile = tl.cast(first_tile, tl.int64) + tile_lanes
        offset = (row * tiles + tile[:, None]) * radix + digit[None, :]
        count = tl.load(Counts + offset, tile[:, None] < tiles, 0)
        prefix = tl.cumsum(count, 0)
        tl.store(Counts + offset, prefix - count + carry[None, :], tile[:, None] < tiles)
        carry += tl.sum(count, 0)
    tl.store(Total + row * radix + digit, carry)


@triton.jit
def _max(left, right):
    return tl.maximum(left, right)


@triton.jit
def radix_digit_scatter(
    RawKeys,
    PriorKeys,
    PriorOrder,
    Counts,
    Total,
    NewKeys,
    NewOrder,
    metadata,
    atoms: tl.constexpr,
    tokens: tl.constexpr,
    shift: tl.constexpr,
    radix: tl.constexpr,
    block_atoms: tl.constexpr,
    tiles: tl.constexpr,
    first_pass: tl.constexpr,
    clamp_keys: tl.constexpr,
    raw_row_stride: tl.constexpr,
    raw_item_stride: tl.constexpr,
    program_start=None,
):
    program = paged_program_id(program_start)
    tile = program % tiles
    row = program // tiles
    lane = tl.arange(0, block_atoms)
    tile_start = tile.to(tl.int64) * block_atoms
    positions = tile_start + lane
    active = positions < atoms
    if first_pass:
        order = positions
        key = _global_token_key(
            RawKeys,
            positions,
            active,
            tokens,
            metadata,
            CLAMP_KEYS=clamp_keys,
            ROW_STRIDE=raw_row_stride,
            ITEM_STRIDE=raw_item_stride,
            row=row,
        )
    else:
        order = tl.load(PriorOrder + row * atoms + positions, active, 0).to(tl.int64)
        key = tl.load(PriorKeys + row * atoms + positions, active, 0).to(tl.int64)
    digit = ((key >> shift) & (radix - 1)).to(tl.int32)
    pairs = tl.where(active, digit * block_atoms + lane, 2147483647)
    sorted_pairs = tl.sort(pairs, descending=False)
    sorted_digit = sorted_pairs // block_atoms
    original_lane = sorted_pairs % block_atoms
    prior_digit = tl.gather(sorted_digit, tl.maximum(lane - 1, 0), axis=0)
    first_lane = tl.where((lane == 0) | (sorted_digit != prior_digit), lane, 0)
    local_rank = lane - tl.associative_scan(first_lane, 0, _max)
    carry = tl.load(Counts + (row * tiles + tile) * radix + sorted_digit, active, 0)
    digits = tl.arange(0, radix)
    total = tl.load(Total + row * radix + digits)
    digit_begin = tl.cumsum(total, 0) - total
    base = tl.gather(digit_begin, tl.minimum(sorted_digit, radix - 1), 0)
    target = row * atoms + base + carry + local_rank
    tl.store(NewOrder + target, tl.gather(order, original_lane, 0), active)
    tl.store(NewKeys + target, tl.gather(key, original_lane, 0), active)


@triton.jit
def radix_boundaries(
    SortedKeys,
    Starts,
    atoms: tl.constexpr,
    tokens: tl.constexpr,
    block: tl.constexpr,
    depth: tl.constexpr,
    program_start=None,
):
    program = paged_program_id(program_start)
    token_blocks: tl.constexpr = triton.cdiv(tokens + 1, block)
    row = program // token_blocks
    token = (program % token_blocks).to(tl.int64) * block + tl.arange(0, block)
    low = tl.full((block,), 0, tl.int64)
    high = tl.full((block,), atoms, tl.int64)
    for _ in range(depth):
        search = low < high
        mid = (low + high) // 2
        key = tl.load(SortedKeys + row * atoms + mid, search, 0).to(tl.int64)
        right = search & (key < token)
        low = tl.where(right, mid + 1, low)
        high = tl.where(search & ~right, mid, high)
    tl.store(Starts + row * (tokens + 1) + token, low, token <= tokens)


def _index_dtype(extent: int) -> torch.dtype:
    return torch.int32 if extent <= INT32_MAX else torch.int64


def _stable_atom_ordering(
    mapping: Tensor,
    tokens: int,
    *,
    compact_order: bool = False,
    offsets: tuple[Tensor, Tensor] | None = None,
    clamp_keys: bool = True,
) -> tuple[Tensor, Tensor]:
    atoms = mapping.shape[-1]
    batch_shape = mapping.shape[:-1]
    rows = mapping.numel() // max(atoms, 1)
    order_dtype = _index_dtype(atoms) if compact_order else torch.int64
    if mapping.numel() == 0 or tokens == 0:
        starts = torch.zeros((*batch_shape, tokens + 1), device=mapping.device, dtype=torch.long)
        order = torch.empty((*batch_shape, atoms), device=mapping.device, dtype=order_dtype)
        return order, starts

    if mapping.dim() == 1:
        mapping_2d = mapping.unsqueeze(0)
    elif mapping.dim() == 2:
        mapping_2d = mapping
    else:
        mapping_2d = mapping.contiguous().reshape(rows, atoms)

    raw_row_stride = 0 if offsets is not None else mapping_2d.stride(0)
    raw_item_stride = mapping_2d.stride(1)

    metadata = None
    if offsets is not None:
        samples = offsets[0].numel() - 1
        metadata = (*offsets, samples, max(1, samples.bit_length()))

    atom_tile = 256
    token_bits = max(1, (tokens - 1).bit_length())
    tiles = _ceil_div(atoms, atom_tile)
    prefix_dtype = _index_dtype(atoms)
    key_dtype = _index_dtype(tokens)
    bytes_per_digit = rows * tiles * prefix_dtype.itemsize
    digit_bits = min(10, token_bits, max(1, ((256 << 20) // max(1, bytes_per_digit)).bit_length() - 1))
    radix = 1 << digit_bits
    block_digits = min(16, radix)
    scan_block_tiles = 64

    counts = torch.empty((rows, tiles, radix), device=mapping.device, dtype=prefix_dtype)
    total = torch.empty((rows, radix), device=mapping.device, dtype=prefix_dtype)

    num_passes = _ceil_div(token_bits, digit_bits)
    order_a = torch.empty((rows, atoms), device=mapping.device, dtype=order_dtype)
    keys_a = torch.empty((rows, atoms), device=mapping.device, dtype=key_dtype)
    if num_passes > 1:
        order_b = torch.empty_like(order_a)
        keys_b = torch.empty_like(keys_a)
    else:
        order_b = order_a
        keys_b = keys_a

    prior_order, new_order = order_a, (order_a if num_passes == 1 else order_b)
    prior_keys, new_keys = keys_a, (keys_a if num_passes == 1 else keys_b)
    if num_passes > 1 and num_passes % 2 == 1:
        new_order = order_a
        prior_order = order_b
        new_keys = keys_a
        prior_keys = keys_b

    for pass_idx, shift in enumerate(range(0, token_bits, digit_bits)):
        first_pass = pass_idx == 0
        launch_program_tiles(
            radix_digit_counts,
            tiles * rows,
            mapping_2d,
            prior_keys,
            counts,
            metadata,
            atoms,
            tokens,
            shift,
            radix,
            atom_tile,
            tiles,
            first_pass,
            clamp_keys,
            raw_row_stride,
            raw_item_stride,
            num_warps=4,
        )
        launch_program_tiles(
            radix_scan_counts,
            (radix // block_digits) * rows,
            counts,
            total,
            radix,
            tiles,
            block_digits,
            scan_block_tiles,
            num_warps=4,
        )
        launch_program_tiles(
            radix_digit_scatter,
            tiles * rows,
            mapping_2d,
            prior_keys,
            prior_order,
            counts,
            total,
            new_keys,
            new_order,
            metadata,
            atoms,
            tokens,
            shift,
            radix,
            atom_tile,
            tiles,
            first_pass,
            clamp_keys,
            raw_row_stride,
            raw_item_stride,
            num_warps=4,
        )
        prior_order, new_order = new_order, prior_order
        prior_keys, new_keys = new_keys, prior_keys

    sorted_order = prior_order.reshape(*batch_shape, atoms)
    sorted_keys = prior_keys
    starts = torch.empty((*batch_shape, tokens + 1), device=mapping.device, dtype=torch.long)
    launch_program_tiles(
        radix_boundaries,
        _ceil_div(tokens + 1, 64) * rows,
        sorted_keys,
        starts,
        atoms,
        tokens,
        64,
        max(1, atoms.bit_length()),
        num_warps=4,
    )
    return sorted_order, starts
