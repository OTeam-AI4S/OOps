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

from collections.abc import Sequence
from functools import lru_cache
from math import prod

import torch
from torch import Tensor

from oops.core._math import _ceil_div, _next_power_of_two
from oops.runtime import INT32_MAX, cuda_device_caps_if_needed, cuda_device_context, empty_contiguous
from oops.runtime.cuda import launch_program_tiles

from .._abi import MSA_LAYOUT_FIELDS
from .._metadata import _validate_msa_layout, _validate_token_offsets
from . import kernel
from .profiles import MSA_MASK_SCHEDULE, PAIR_MASK_SCHEDULE
from .schedule import MsaMaskProblem, PairMaskProblem

_PAIR_LAYOUT_CACHE_SAMPLES = 256


def _copy_layout(device: torch.device, *tables: Sequence[tuple[int, ...]]) -> Tensor:
    fields = [field for table in tables for record in table for field in record]
    # The capture's host allocator pool retains pinned metadata for replay.
    return torch.tensor(fields, device="cpu", dtype=torch.int64, pin_memory=True).to(device=device, non_blocking=True)


def _select_msa_tiles(device: torch.device, max_rows: int, max_tokens: int, total_tokens: int, dtype: torch.dtype):
    problem = MsaMaskProblem(
        max_rows=max(1, max_rows),
        max_tokens=max(1, max_tokens),
        total_tokens=max(1, total_tokens),
        dtype=dtype,
    )
    target = cuda_device_caps_if_needed(device, MSA_MASK_SCHEDULE.target_changes_config(problem))
    config = MSA_MASK_SCHEDULE.resolve(problem, target=target)
    block_tokens = min(config.block_tokens, _next_power_of_two(max(1, max_tokens)))
    block_rows = min(config.block_rows, _next_power_of_two(max(1, max_rows)))
    return block_rows, block_tokens, config.num_warps


def _select_pair_config(device: torch.device, max_tokens: int, total_pairs: int, dtype: torch.dtype):
    problem = PairMaskProblem(max_tokens=max(1, max_tokens), total_pairs=max(1, total_pairs), dtype=dtype)
    target = cuda_device_caps_if_needed(device, PAIR_MASK_SCHEDULE.target_changes_config(problem))
    return PAIR_MASK_SCHEDULE.resolve(problem, target=target)


def _sample_msa_strides(values: Tensor, raw_offset: int, m: int, n: int, token_major: bool) -> tuple[int, int, int]:
    if values.ndim == 1:
        s0 = values.stride(0)
        return raw_offset * s0, (s0 if token_major else n * s0), (m * s0 if token_major else s0)
    if values.ndim == 2:
        s0, s1 = values.stride(0), values.stride(1)
        return raw_offset * s0, (s1 if token_major else s0), (s0 if token_major else s1)
    sb, s1, s2 = values.stride(0), values.stride(1), values.stride(2)
    return raw_offset * sb, (s2 if token_major else s1), (s1 if token_major else s2)


def _any_nested(
    values: Tensor, sizes: list[list[int]], offsets: list[int], token_major: bool, *, pair: bool = False
) -> Tensor:
    max_tokens = max((n for _, n in sizes), default=0)
    if not max_tokens:
        return torch.empty(0, device=values.device, dtype=torch.bool)
    max_rows = max((m for m, n in sizes if n), default=0)
    total_tokens = sum(n for _, n in sizes)
    block_rows, block_tokens, num_warps = _select_msa_tiles(
        values.device, max_rows, max_tokens, total_tokens, values.dtype
    )
    layout = []
    out_begin = tile_begin = 0
    for (m, n), raw_offset in zip(sizes, offsets, strict=False):
        if n:
            token_tiles = _ceil_div(n, block_tokens)
            tile_stop = tile_begin + token_tiles
            base_offset, row_stride, col_stride = _sample_msa_strides(values, raw_offset, m, n, token_major)
            layout.append((base_offset, out_begin, m, n, row_stride, col_stride, tile_begin, tile_stop))
            tile_begin = tile_stop
        out_begin += n

    out = torch.empty(out_begin, device=values.device, dtype=torch.bool)
    pair_config = None
    pair_plan = None
    if pair:
        lengths = [n for _, n in sizes]
        total_pairs = sum(n * n for n in lengths)
        pair_config = _select_pair_config(values.device, max_tokens, max(1, total_pairs), torch.bool)
        pair_plan = _pair_layout(lengths, (0, *lengths), 1, pair_config.block_pairs)
    table = _copy_layout(values.device, layout, () if pair_plan is None else pair_plan[3])
    launch_program_tiles(
        kernel.msa_any,
        tile_begin,
        values,
        out,
        table,
        len(layout),
        0,
        0,
        1,
        1,
        block_rows,
        block_tokens,
        NESTED=True,
        num_warps=num_warps,
    )
    if pair_plan is None:
        return out
    assert pair_config is not None
    return _launch_pair_nested(out, pair_plan, table[len(layout) * MSA_LAYOUT_FIELDS :], 1, pair_config)


@lru_cache(maxsize=32)
def _cached_pair_layout(
    lengths: tuple[int, ...],
    base_offsets: tuple[int, ...],
    block_pairs: int,
) -> tuple[int, int, int, tuple[tuple[int, int, int, int, int], ...]]:
    layout = []
    max_base = out_begin = tile_begin = 0
    for n, base in zip(lengths, base_offsets, strict=False):
        if n > 3_037_000_499:
            raise ValueError("pair_mask_from_token_mask token length overflows int64 square storage")
        if n:
            tile_end = tile_begin + _ceil_div(n * n, block_pairs)
            layout.append((base, out_begin, n, tile_begin, tile_end))
            tile_begin = tile_end
            max_base = max(max_base, base + n)
        out_begin += n * n
    return max_base, out_begin, tile_begin, tuple(layout)


def _pair_layout(
    lengths: list[int],
    raw_bounds: Sequence[int],
    base_step: int,
    block_pairs: int,
) -> tuple[int, int, int, tuple[tuple[int, int, int, int, int], ...]]:
    if raw_bounds == (0, *lengths) and base_step == 1:
        acc = 0
        bases = []
        for n in lengths:
            bases.append(acc)
            acc += n
        base_tuple = tuple(bases)
    else:
        base_tuple = tuple(bound * base_step for bound in raw_bounds[:-1])
    if len(lengths) <= _PAIR_LAYOUT_CACHE_SAMPLES:
        return _cached_pair_layout(tuple(lengths), base_tuple, block_pairs)
    layout = []
    max_base = out_begin = tile_begin = 0
    for n, base in zip(lengths, base_tuple, strict=False):
        if n > 3_037_000_499:
            raise ValueError("pair_mask_from_token_mask token length overflows int64 square storage")
        if n:
            tile_end = tile_begin + _ceil_div(n * n, block_pairs)
            layout.append((base, out_begin, n, tile_begin, tile_end))
            tile_begin = tile_end
            max_base = max(max_base, base + n)
        out_begin += n * n
    return max_base, out_begin, tile_begin, tuple(layout)


def _launch_pair_nested(
    values: Tensor,
    plan: tuple[int, int, int, tuple[tuple[int, int, int, int, int], ...]],
    table: Tensor | None,
    token_stride: int,
    config,
) -> Tensor:
    max_base, pairs, tiles, layout = plan
    out = torch.empty(pairs, device=values.device, dtype=torch.bool)
    if tiles:
        wide = max(max_base * max(1, abs(token_stride)), pairs) >= INT32_MAX
        launch_program_tiles(
            kernel.pair_mask,
            tiles,
            values,
            out,
            _copy_layout(values.device, layout) if table is None else table,
            len(layout),
            0,
            token_stride,
            config.block_pairs,
            wide,
            NESTED=True,
            num_warps=config.num_warps,
        )
    return out


def _msa_impl(values: Tensor, sizes: Tensor, offsets: Tensor, pair: bool, token_major: bool) -> Tensor:
    with cuda_device_context(values.device):
        shape, bounds = _validate_msa_layout(sizes, offsets, values.shape[0], prod(values.shape[1:]))
        return _any_nested(values, shape, bounds, token_major, pair=pair)


def _pair_impl(values: Tensor, offsets: Tensor) -> Tensor:
    with cuda_device_context(values.device):
        bounds = _validate_token_offsets(offsets, values.shape[0])
        lengths = [right - left for left, right in zip(bounds, bounds[1:])]
        if values.ndim == 2:
            if any(length != 1 for length in lengths):
                raise ValueError("pair_mask_from_token_mask rectangular offsets must cover one element per sample")
            lengths = [values.shape[1]] * len(lengths)
            base_step = values.stride(0)
            token_stride = values.stride(1)
        else:
            base_step = values.stride(0)
            token_stride = values.stride(0)
        max_tokens = max(lengths, default=0)
        total_pairs = sum(n * n for n in lengths)
        config = _select_pair_config(values.device, max(1, max_tokens), max(1, total_pairs), values.dtype)
        plan = _pair_layout(lengths, bounds, base_step, config.block_pairs)
        return _launch_pair_nested(values, plan, None, token_stride, config)


def _dense_msa_impl(msa_mask: Tensor, pair: bool) -> Tensor:
    prefix = tuple(msa_mask.shape[:-2])
    m, n = msa_mask.shape[-2], msa_mask.shape[-1]
    batches = prod(prefix)
    token_shape = (*prefix, n)
    pair_shape = (*prefix, n, n)
    if n > 3_037_000_499 and pair:
        raise ValueError("pair_mask_from_msa_mask token length overflows int64 square storage")
    if batches == 0 or n == 0:
        return empty_contiguous(pair_shape if pair else token_shape, device=msa_mask.device, dtype=torch.bool)
    with cuda_device_context(msa_mask.device):
        block_rows, block_tokens, num_warps = _select_msa_tiles(msa_mask.device, m, n, batches * n, msa_mask.dtype)
        token_tiles = _ceil_div(n, block_tokens)
        token_out = torch.empty(token_shape, device=msa_mask.device, dtype=torch.bool)
        strides = msa_mask.stride()
        launch_program_tiles(
            kernel.msa_any,
            batches * token_tiles,
            msa_mask,
            token_out,
            msa_mask,
            0,
            m,
            n,
            strides[-2],
            strides[-1],
            block_rows,
            block_tokens,
            NESTED=False,
            PREFIX=prefix,
            PREFIX_STRIDES=strides[:-2],
            num_warps=num_warps,
        )
        if not pair:
            return token_out
        return _dense_pair_impl(token_out)


def _dense_pair_impl(token_mask: Tensor) -> Tensor:
    prefix = tuple(token_mask.shape[:-1])
    n = token_mask.shape[-1]
    if n > 3_037_000_499:
        raise ValueError("pair_mask_from_token_mask token length overflows int64 square storage")
    batches = prod(prefix)
    out_shape = (*prefix, n, n)
    if batches == 0 or n == 0:
        return empty_contiguous(out_shape, device=token_mask.device, dtype=torch.bool)
    with cuda_device_context(token_mask.device):
        total_pairs = batches * n * n
        config = _select_pair_config(token_mask.device, n, total_pairs, token_mask.dtype)
        tiles_per_batch = _ceil_div(n * n, config.block_pairs)
        out = torch.empty(out_shape, device=token_mask.device, dtype=torch.bool)
        strides = token_mask.stride()
        max_in_offset = sum((ext - 1) * abs(st) for ext, st in zip(token_mask.shape, strides, strict=True))
        wide = max(max_in_offset + 1, total_pairs) >= INT32_MAX
        launch_program_tiles(
            kernel.pair_mask,
            batches * tiles_per_batch,
            token_mask,
            out,
            token_mask,
            0,
            n,
            strides[-1],
            config.block_pairs,
            wide,
            NESTED=False,
            PREFIX=prefix,
            PREFIX_STRIDES=strides[:-1],
            num_warps=config.num_warps,
        )
        return out
