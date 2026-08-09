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

from math import prod

import torch
import triton
import triton.language as tl
from torch import Tensor

from oops.core.triton import paged_program_id, row_offset
from oops.runtime import cuda_device_context, plain_tensor_call
from oops.runtime.cuda import launch_program_tiles

_RADIX_BITS = 4
_RADIX = 1 << _RADIX_BITS
_SORT_BLOCK = 256
_MAX_PARTITIONS = 512
_HIST_WORKSPACE_BYTES = 16 << 20
_SCAN_BLOCK = 512
_SIGNED_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64)


@triton.jit
def _extract_digit(key, shift: tl.constexpr, bits: tl.constexpr, signed: tl.constexpr):
    if bits == 64:
        unsigned = key.to(tl.uint64, bitcast=True)
        if signed:
            unsigned = unsigned ^ (tl.full((), 1, tl.uint64) << 63)
        return ((unsigned >> shift) & 0xF).to(tl.int32)
    elif bits == 32:
        unsigned = key.to(tl.uint32, bitcast=True)
        if signed:
            unsigned = unsigned ^ 0x80000000
        return ((unsigned >> shift) & 0xF).to(tl.int32)
    elif bits == 16:
        unsigned = key.to(tl.uint16, bitcast=True).to(tl.uint32)
        if signed:
            unsigned = unsigned ^ 0x8000
        return ((unsigned >> shift) & 0xF).to(tl.int32)
    else:
        unsigned = key.to(tl.uint8, bitcast=True).to(tl.uint32)
        if signed:
            unsigned = unsigned ^ 0x80
        return ((unsigned >> shift) & 0xF).to(tl.int32)


@triton.jit
def _load_input_keys(keys_ptr, batch, col, width, live, layout: tl.constexpr):
    if layout is None:
        return tl.load(keys_ptr + batch * width + col, mask=live, other=0)
    else:
        batch_shape: tl.constexpr = layout[0]
        batch_strides: tl.constexpr = layout[1]
        col_stride: tl.constexpr = layout[2]
        negative: tl.constexpr = layout[3]
        base = row_offset(batch, batch_shape, batch_strides)
        value = tl.load(keys_ptr + base + col * col_stride, mask=live, other=0)
        if negative:
            value = -value
        return value


@triton.jit(do_not_specialize=("width", "partitions", "tiles_per_part", "total_tiles"))
def _radix_histogram(
    keys_ptr,
    hist_ptr,
    width,
    partitions,
    tiles_per_part,
    total_tiles,
    shift: tl.constexpr,
    bits: tl.constexpr,
    signed: tl.constexpr,
    first_pass: tl.constexpr,
    input_layout: tl.constexpr,
    block: tl.constexpr,
    program_start=None,
):
    width = tl.cast(width, tl.int64)
    partitions = tl.cast(partitions, tl.int64)
    tiles_per_part = tl.cast(tiles_per_part, tl.int64)
    total_tiles = tl.cast(total_tiles, tl.int64)
    program = paged_program_id(program_start)
    batch = program // partitions
    part = program % partitions
    tile_start = part * tiles_per_part
    tile_stop = tl.minimum(total_tiles, tile_start + tiles_per_part)
    lanes = tl.arange(0, block).to(tl.int64)
    buckets = tl.arange(0, 16)
    counts = tl.zeros((16,), dtype=tl.int64)
    for tile in range(tile_start, tile_stop):
        col = tile * block + lanes
        live = col < width
        if first_pass:
            key = _load_input_keys(keys_ptr, batch, col, width, live, input_layout)
        else:
            key = tl.load(keys_ptr + batch * width + col, mask=live, other=0)
        digit = _extract_digit(key, shift, bits, signed)
        match = live[:, None] & (digit[:, None] == buckets[None, :])
        counts += tl.sum(match.to(tl.int32), axis=0).to(tl.int64)
    tl.store(hist_ptr + (batch * 16 + buckets.to(tl.int64)) * partitions + part, counts)


@triton.jit(do_not_specialize=("partitions",))
def _radix_scan_histograms(
    hist_ptr,
    partitions,
    max_partitions: tl.constexpr,
    program_start=None,
):
    partitions = tl.cast(partitions, tl.int64)
    batch = paged_program_id(program_start)
    part_lanes = tl.arange(0, max_partitions).to(tl.int64)
    live = part_lanes < partitions
    running = tl.full((), 0, tl.int64)
    for digit in tl.static_range(0, 16):
        address = hist_ptr + (batch * 16 + digit) * partitions + part_lanes
        counts = tl.load(address, mask=live, other=0)
        inclusive = tl.cumsum(counts, axis=0)
        exclusive = inclusive - counts + running
        tl.store(address, exclusive, mask=live)
        running += tl.sum(counts, axis=0)


@triton.jit(do_not_specialize=("width", "partitions", "tiles_per_part", "total_tiles"))
def _radix_scatter(
    keys_ptr,
    order_ptr,
    hist_ptr,
    out_keys_ptr,
    out_order_ptr,
    width,
    partitions,
    tiles_per_part,
    total_tiles,
    shift: tl.constexpr,
    bits: tl.constexpr,
    signed: tl.constexpr,
    first_pass: tl.constexpr,
    input_layout: tl.constexpr,
    block: tl.constexpr,
    program_start=None,
):
    width = tl.cast(width, tl.int64)
    partitions = tl.cast(partitions, tl.int64)
    tiles_per_part = tl.cast(tiles_per_part, tl.int64)
    total_tiles = tl.cast(total_tiles, tl.int64)
    program = paged_program_id(program_start)
    batch = program // partitions
    part = program % partitions
    tile_start = part * tiles_per_part
    tile_stop = tl.minimum(total_tiles, tile_start + tiles_per_part)
    lanes = tl.arange(0, block).to(tl.int64)
    buckets = tl.arange(0, 16)
    offsets = tl.load(hist_ptr + (batch * 16 + buckets.to(tl.int64)) * partitions + part)
    row_base = batch * width
    for tile in range(tile_start, tile_stop):
        col = tile * block + lanes
        live = col < width
        if first_pass:
            key = _load_input_keys(keys_ptr, batch, col, width, live, input_layout)
            original = col
        else:
            key = tl.load(keys_ptr + row_base + col, mask=live, other=0)
            original = tl.load(order_ptr + row_base + col, mask=live, other=0)
        digit = _extract_digit(key, shift, bits, signed)
        match = live[:, None] & (digit[:, None] == buckets[None, :])
        match_i32 = match.to(tl.int32)
        exc_rank = (tl.cumsum(match_i32, axis=0) - match_i32).to(tl.int64)
        dest = tl.sum(tl.where(match, offsets[None, :] + exc_rank, 0), axis=1)
        offsets += tl.sum(match_i32, axis=0).to(tl.int64)
        tl.store(out_keys_ptr + row_base + dest, key, mask=live)
        tl.store(out_order_ptr + row_base + dest, original, mask=live)


def _input_key_layout(keys: Tensor) -> tuple[tuple[int, ...], tuple[int, ...], int, bool] | None:
    negative = keys.is_neg()
    if keys.is_contiguous() and not negative:
        return None
    return tuple(keys.shape[:-1]), tuple(keys.stride()[:-1]), keys.stride(-1), negative


def _launch_radix_sort(keys: Tensor) -> tuple[Tensor, Tensor]:
    keys_out = torch.empty(keys.shape, device=keys.device, dtype=keys.dtype)
    order_out = torch.empty(keys.shape, device=keys.device, dtype=torch.long)
    elements = keys.numel()
    if elements == 0:
        return keys_out, order_out
    width = keys.shape[-1]
    batches = prod(keys.shape[:-1])
    bits = keys.element_size() * 8
    signed = keys.dtype in _SIGNED_DTYPES
    num_passes = bits // _RADIX_BITS
    total_tiles = triton.cdiv(width, _SORT_BLOCK)
    max_parts_by_mem = max(1, _HIST_WORKSPACE_BYTES // (batches * _RADIX * 8))
    partitions = min(total_tiles, _MAX_PARTITIONS, max_parts_by_mem)
    tiles_per_part = triton.cdiv(total_tiles, partitions)
    input_layout = _input_key_layout(keys)
    with cuda_device_context(keys.device):
        tmp_keys = torch.empty_like(keys_out)
        tmp_order = torch.empty_like(order_out)
        hist = torch.empty((batches * _RADIX * partitions,), device=keys.device, dtype=torch.int64)
        part_programs = batches * partitions
        for step in range(num_passes):
            first_pass = step == 0
            shift = step * _RADIX_BITS
            src_keys = keys if first_pass else (tmp_keys if step % 2 == 1 else keys_out)
            src_order = tmp_order if first_pass or step % 2 == 1 else order_out
            dst_keys = tmp_keys if step % 2 == 0 else keys_out
            dst_order = tmp_order if step % 2 == 0 else order_out
            layout = input_layout if first_pass else None
            launch_program_tiles(
                _radix_histogram,
                part_programs,
                src_keys,
                hist,
                width,
                partitions,
                tiles_per_part,
                total_tiles,
                shift,
                bits,
                signed,
                first_pass,
                layout,
                _SORT_BLOCK,
                num_warps=4,
            )
            launch_program_tiles(
                _radix_scan_histograms,
                batches,
                hist,
                partitions,
                _MAX_PARTITIONS,
                num_warps=4,
            )
            launch_program_tiles(
                _radix_scatter,
                part_programs,
                src_keys,
                src_order,
                hist,
                dst_keys,
                dst_order,
                width,
                partitions,
                tiles_per_part,
                total_tiles,
                shift,
                bits,
                signed,
                first_pass,
                layout,
                _SORT_BLOCK,
                num_warps=8,
            )
    return keys_out, order_out


@triton.jit(do_not_specialize=("length", "tiles_per_part", "total_tiles"))
def _scan_partition_sums(
    data_ptr,
    part_sums_ptr,
    length,
    tiles_per_part,
    total_tiles,
    block: tl.constexpr,
):
    length = tl.cast(length, tl.int64)
    tiles_per_part = tl.cast(tiles_per_part, tl.int64)
    total_tiles = tl.cast(total_tiles, tl.int64)
    part = tl.program_id(0).to(tl.int64)
    tile_start = part * tiles_per_part
    tile_stop = tl.minimum(total_tiles, tile_start + tiles_per_part)
    lanes = tl.arange(0, block).to(tl.int64)
    total = tl.full((), 0, tl.int64)
    for tile in range(tile_start, tile_stop):
        index = tile * block + lanes
        values = tl.load(data_ptr + index, mask=index < length, other=0).to(tl.int64)
        total += tl.sum(values, axis=0)
    tl.store(part_sums_ptr + part, total)


@triton.jit(do_not_specialize=("length", "partitions", "tiles_per_part", "total_tiles"))
def _scan_add_prefixes(
    data_ptr,
    part_sums_ptr,
    length,
    partitions,
    tiles_per_part,
    total_tiles,
    block: tl.constexpr,
    max_partitions: tl.constexpr,
):
    length = tl.cast(length, tl.int64)
    partitions = tl.cast(partitions, tl.int64)
    tiles_per_part = tl.cast(tiles_per_part, tl.int64)
    total_tiles = tl.cast(total_tiles, tl.int64)
    part = tl.program_id(0).to(tl.int64)
    part_lanes = tl.arange(0, max_partitions).to(tl.int64)
    totals = tl.load(part_sums_ptr + part_lanes, mask=part_lanes < partitions, other=0)
    carry = tl.sum(tl.where(part_lanes < part, totals, 0), axis=0)
    tile_start = part * tiles_per_part
    tile_stop = tl.minimum(total_tiles, tile_start + tiles_per_part)
    lanes = tl.arange(0, block).to(tl.int64)
    for tile in range(tile_start, tile_stop):
        index = tile * block + lanes
        live = index < length
        values = tl.load(data_ptr + index, mask=live, other=0).to(tl.int64)
        scanned = tl.cumsum(values, axis=0) + carry
        tl.store(data_ptr + index, scanned, mask=live)
        carry += tl.sum(values, axis=0)


def _inclusive_cumsum_inplace(values: Tensor) -> None:
    r"""Compute an in-place 1D inclusive prefix sum on a contiguous CUDA integer tensor."""
    length = values.numel()
    if length == 0:
        return
    total_tiles = triton.cdiv(length, _SCAN_BLOCK)
    partitions = min(total_tiles, _MAX_PARTITIONS)
    tiles_per_part = triton.cdiv(total_tiles, partitions)
    with cuda_device_context(values.device):
        part_sums = torch.empty((partitions,), device=values.device, dtype=torch.int64)
        _scan_partition_sums[(partitions,)](
            values,
            part_sums,
            length,
            tiles_per_part,
            total_tiles,
            _SCAN_BLOCK,
            num_warps=4,
        )
        _scan_add_prefixes[(partitions,)](
            values,
            part_sums,
            length,
            partitions,
            tiles_per_part,
            total_tiles,
            _SCAN_BLOCK,
            _MAX_PARTITIONS,
            num_warps=4,
        )


@triton.jit(do_not_specialize=("length",))
def _gather_vector(
    values_ptr,
    order_ptr,
    out_ptr,
    length,
    value_stride: tl.constexpr,
    order_stride: tl.constexpr,
    value_negative: tl.constexpr,
    order_negative: tl.constexpr,
    block: tl.constexpr,
    program_start=None,
):
    length = tl.cast(length, tl.int64)
    position = paged_program_id(program_start) * block + tl.arange(0, block).to(tl.int64)
    live = position < length
    index = tl.load(order_ptr + position * order_stride, mask=live, other=0).to(tl.int64)
    if order_negative:
        index = -index
    value = tl.load(values_ptr + index * value_stride, mask=live, other=0)
    if value_negative:
        value = -value
    tl.store(out_ptr + position, value, mask=live)


def _run_gather_1d(values: Tensor, order: Tensor) -> Tensor:
    length = order.shape[0]
    out = torch.empty((length,), device=values.device, dtype=values.dtype)
    if length == 0:
        return out
    with cuda_device_context(values.device):
        launch_program_tiles(
            _gather_vector,
            triton.cdiv(length, 256),
            values,
            order,
            out,
            length,
            values.stride(0),
            order.stride(0),
            values.is_neg(),
            order.is_neg(),
            256,
            num_warps=4,
        )
    return out


@torch.library.custom_op("oops::_csr_gather_1d_cuda", mutates_args=(), device_types="cuda")
def _gather_1d_op(values: Tensor, order: Tensor) -> Tensor:
    return _run_gather_1d(values, order)


@_gather_1d_op.register_fake
def _gather_1d_fake(values: Tensor, order: Tensor) -> Tensor:
    return torch.empty((order.shape[0],), device=values.device, dtype=values.dtype)


def _permute_vector_cuda(values: Tensor, order: Tensor) -> Tensor:
    operation = _run_gather_1d if plain_tensor_call(values, order) else _gather_1d_op
    return operation(values, order)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
_NEGATIVE_DISPATCH.impl("_csr_gather_1d_cuda", torch.library.fallthrough_kernel)
