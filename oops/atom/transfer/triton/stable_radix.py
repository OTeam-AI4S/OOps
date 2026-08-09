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
def _global_token_key(Mapping, source, active, tokens, metadata):
    local = tl.load(Mapping + source, active, 0).to(tl.int64)
    if metadata is None:
        return tl.minimum(tl.maximum(local, 0), tokens - 1)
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
def _digit_counts(
    Keys,
    Order,
    Counts,
    metadata,
    atoms: tl.constexpr,
    tokens: tl.constexpr,
    shift: tl.constexpr,
    radix: tl.constexpr,
    block_atoms: tl.constexpr,
    tiles: tl.constexpr,
    first: tl.constexpr,
    program_start=None,
):
    program = paged_program_id(program_start)
    tile = program % tiles
    row = program // tiles
    position = tile.to(tl.int64) * block_atoms + tl.arange(0, block_atoms)
    if first:
        source = position
    else:
        source = tl.load(Order + row * atoms + position, position < atoms, 0).to(tl.int64)
    key = _global_token_key(Keys, row * atoms + source, position < atoms, tokens, metadata)
    digit = ((key >> shift) & (radix - 1)).to(tl.int32)
    counts = tl.histogram(digit, radix, mask=position < atoms)
    tl.store(Counts + (row * tiles + tile) * radix + tl.arange(0, radix), counts)


@triton.jit
def _scan_count_panels(
    Counts,
    Panel,
    radix: tl.constexpr,
    tiles: tl.constexpr,
    panels: tl.constexpr,
    block_digits: tl.constexpr,
    panel_tiles: tl.constexpr,
    program_start=None,
):
    program = paged_program_id(program_start)
    digit_blocks: tl.constexpr = radix // block_digits
    row = program // (digit_blocks * panels)
    panel = program // digit_blocks % panels
    digit = program % digit_blocks * block_digits + tl.arange(0, block_digits)
    tile = panel * panel_tiles + tl.arange(0, panel_tiles)
    offset = (row * tiles + tile[:, None]) * radix + digit[None, :]
    count = tl.load(Counts + offset, tile[:, None] < tiles, 0)
    prefix = tl.cumsum(count, 0)
    tl.store(Counts + offset, prefix - count, tile[:, None] < tiles)
    tl.store(Panel + (row * panels + panel) * radix + digit, tl.sum(count, 0))


@triton.jit
def _scan_counts(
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
def _digit_scatter(
    Keys,
    Permutation,
    Counts,
    Total,
    Panel,
    NewPermutation,
    metadata,
    atoms: tl.constexpr,
    tokens: tl.constexpr,
    shift: tl.constexpr,
    radix: tl.constexpr,
    block_atoms: tl.constexpr,
    tiles: tl.constexpr,
    panels: tl.constexpr,
    panel_tiles: tl.constexpr,
    first: tl.constexpr,
    program_start=None,
):
    program = paged_program_id(program_start)
    tile = program % tiles
    row = program // tiles
    lane = tl.arange(0, block_atoms)
    tile_start = tile.to(tl.int64) * block_atoms
    positions = tile_start + lane
    active = positions < atoms
    if first:
        order = positions
    else:
        order = tl.load(Permutation + row * atoms + positions, active, 0).to(tl.int64)
    key = _global_token_key(Keys, row * atoms + order, active, tokens, metadata)
    digit = ((key >> shift) & (radix - 1)).to(tl.int32)
    pairs = tl.where(active, digit * block_atoms + lane, 2147483647)
    sorted_pairs = tl.sort(pairs, descending=False)
    sorted_digit = sorted_pairs // block_atoms
    original_lane = sorted_pairs % block_atoms
    prior_digit = tl.gather(sorted_digit, tl.maximum(lane - 1, 0), axis=0)
    first_lane = tl.where((lane == 0) | (sorted_digit != prior_digit), lane, 0)
    local_rank = lane - tl.associative_scan(first_lane, 0, _max)
    carry = tl.load(Counts + (row * tiles + tile) * radix + sorted_digit, active, 0)
    if panels > 1:
        carry += tl.load(Panel + (row * panels + tile // panel_tiles) * radix + sorted_digit, active, 0)
    digits = tl.arange(0, radix)
    total = tl.load(Total + row * radix + digits)
    digit_begin = tl.cumsum(total, 0) - total
    base = tl.gather(digit_begin, tl.minimum(sorted_digit, radix - 1), 0)
    target = row * atoms + base + carry + local_rank
    tl.store(NewPermutation + target, tl.gather(order, original_lane, 0), active)


@triton.jit
def _check_nondecreasing_keys(
    Keys,
    Flag,
    metadata,
    atoms,
    tokens,
    block_atoms: tl.constexpr,
    tiles,
    program_start=None,
):
    program = paged_program_id(program_start)
    tiles_i64 = tl.cast(tiles, tl.int64)
    atoms_i64 = tl.cast(atoms, tl.int64)
    tokens_i64 = tl.cast(tokens, tl.int64)
    tile = program % tiles_i64
    row = program // tiles_i64
    lane = tl.arange(0, block_atoms)
    pos = tile * block_atoms + lane.to(tl.int64)
    active = pos < atoms_i64
    key = _global_token_key(Keys, row * atoms_i64 + pos, active, tokens_i64, metadata)
    prev_in_tile = tl.gather(key, tl.maximum(lane - 1, 0), axis=0)
    unordered = (lane > 0) & active & (key < prev_in_tile)
    has_disorder = tl.max(unordered.to(tl.int32), axis=0) != 0
    if tile > 0 and tile * block_atoms < atoms_i64:
        first_pos = tile * block_atoms
        k_first = _global_token_key(Keys, row * atoms_i64 + first_pos, True, tokens_i64, metadata)
        k_before = _global_token_key(Keys, row * atoms_i64 + first_pos - 1, True, tokens_i64, metadata)
        has_disorder = has_disorder | (k_first < k_before)
    if has_disorder:
        tl.store(Flag, 1)


@triton.jit
def _boundaries(
    Keys,
    Order,
    Starts,
    metadata,
    atoms: tl.constexpr,
    tokens: tl.constexpr,
    block: tl.constexpr,
    depth: tl.constexpr,
    has_order: tl.constexpr = True,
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
        if has_order:
            source = tl.load(Order + row * atoms + mid, search, 0).to(tl.int64)
        else:
            source = mid
        key = _global_token_key(Keys, row * atoms + source, search, tokens, metadata)
        right = search & (key < token)
        low = tl.where(right, mid + 1, low)
        high = tl.where(search & ~right, mid, high)
    tl.store(Starts + row * (tokens + 1) + token, low, token <= tokens)


def _prefix_dtype(atoms: int) -> torch.dtype:
    return torch.int32 if atoms <= INT32_MAX else torch.int64


def _maybe_monotone_atom_ordering(
    mapping: Tensor,
    tokens: int,
    *,
    compact_order: bool = False,
    offsets: tuple[Tensor, Tensor] | None = None,
) -> tuple[Tensor | None, Tensor]:
    atoms = mapping.shape[-1]
    rows = mapping.numel() // max(atoms, 1)
    if mapping.numel() == 0:
        starts = torch.zeros((*mapping.shape[:-1], tokens + 1), device=mapping.device, dtype=torch.long)
        return None, starts
    metadata = None
    if offsets is not None:
        samples = offsets[0].numel() - 1
        metadata = (*offsets, samples, samples.bit_length())
    if atoms <= 1:
        starts = torch.empty((*mapping.shape[:-1], tokens + 1), device=mapping.device, dtype=torch.long)
        launch_program_tiles(
            _boundaries,
            _ceil_div(tokens + 1, 64) * rows,
            mapping,
            mapping,
            starts,
            metadata,
            atoms,
            tokens,
            64,
            max(1, atoms.bit_length()),
            False,
        )
        return None, starts
    if not torch.cuda.is_current_stream_capturing():
        check_block = 512
        check_tiles = _ceil_div(atoms, check_block)
        disorder_flag = torch.zeros((), device=mapping.device, dtype=torch.int32)
        launch_program_tiles(
            _check_nondecreasing_keys,
            check_tiles * rows,
            mapping,
            disorder_flag,
            metadata,
            atoms,
            tokens,
            check_block,
            check_tiles,
            num_warps=4,
        )
        if int(disorder_flag.item()) == 0:
            starts = torch.empty((*mapping.shape[:-1], tokens + 1), device=mapping.device, dtype=torch.long)
            launch_program_tiles(
                _boundaries,
                _ceil_div(tokens + 1, 64) * rows,
                mapping,
                mapping,
                starts,
                metadata,
                atoms,
                tokens,
                64,
                atoms.bit_length(),
                False,
            )
            return None, starts
    return _stable_atom_ordering(mapping, tokens, compact_order=compact_order, offsets=offsets)


def _stable_atom_ordering(
    mapping: Tensor,
    tokens: int,
    *,
    compact_order: bool = False,
    offsets: tuple[Tensor, Tensor] | None = None,
) -> tuple[Tensor, Tensor]:
    atoms = mapping.shape[-1]
    rows = mapping.numel() // max(atoms, 1)
    starts = torch.empty((*mapping.shape[:-1], tokens + 1), device=mapping.device, dtype=torch.long)
    order_dtype = torch.uint32 if compact_order and atoms <= (1 << 32) else torch.int64
    order = torch.empty_like(mapping, dtype=order_dtype)
    if mapping.numel() == 0:
        starts.zero_()
        return order, starts
    metadata = None
    if offsets is not None:
        samples = offsets[0].numel() - 1
        metadata = (*offsets, samples, samples.bit_length())
    atom_tile = 256
    token_bits = max(1, (tokens - 1).bit_length())
    tiles = _ceil_div(atoms, atom_tile)
    prefix_dtype = _prefix_dtype(atoms)
    bytes_per_digit = rows * tiles * prefix_dtype.itemsize
    digit_bits = min(10, token_bits, max(1, ((256 << 20) // bytes_per_digit).bit_length() - 1))
    radix = 1 << digit_bits
    block_digits = min(16, radix)
    panel_tiles = 128
    panels = _ceil_div(tiles, panel_tiles)
    counts = torch.empty((rows, tiles, radix), device=mapping.device, dtype=prefix_dtype)
    panel = torch.empty((rows, panels, radix), device=mapping.device, dtype=prefix_dtype)
    total = panel if panels == 1 else torch.empty((rows, radix), device=mapping.device, dtype=prefix_dtype)
    prior_order = order
    alternate = torch.empty_like(order) if token_bits > digit_bits else order
    new_order = order if _ceil_div(token_bits, digit_bits) % 2 else alternate
    for shift in range(0, token_bits, digit_bits):
        launch_program_tiles(
            _digit_counts,
            tiles * rows,
            mapping,
            prior_order,
            counts,
            metadata,
            atoms,
            tokens,
            shift,
            radix,
            atom_tile,
            tiles,
            shift == 0,
        )
        launch_program_tiles(
            _scan_count_panels,
            panels * radix // block_digits * rows,
            counts,
            panel,
            radix,
            tiles,
            panels,
            block_digits,
            panel_tiles,
        )
        if panels > 1:
            launch_program_tiles(
                _scan_counts, radix // block_digits * rows, panel, total, radix, panels, block_digits, 32
            )
        launch_program_tiles(
            _digit_scatter,
            tiles * rows,
            mapping,
            prior_order,
            counts,
            total,
            panel,
            new_order,
            metadata,
            atoms,
            tokens,
            shift,
            radix,
            atom_tile,
            tiles,
            panels,
            panel_tiles,
            shift == 0,
        )
        prior_order = new_order
        new_order = alternate if new_order is order else order
    launch_program_tiles(
        _boundaries,
        _ceil_div(tokens + 1, 64) * rows,
        mapping,
        order,
        starts,
        metadata,
        atoms,
        tokens,
        64,
        atoms.bit_length(),
    )
    return order, starts
