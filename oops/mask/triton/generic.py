# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from math import prod

import torch
from torch import Tensor

from oops.core.math import ceil_div, next_power_of_two
from oops.runtime import INT32_MAX, cuda_device_caps_if_needed, cuda_device_context, empty_contiguous
from oops.runtime.cuda import launch_program_tiles

from .._abi import MSA_LAYOUT_FIELDS
from .._metadata import _validate_msa_layout, _validate_token_offsets
from . import kernel
from .profiles import MSA_MASK_SCHEDULE, PAIR_MASK_SCHEDULE
from .schedule import MsaMaskProblem, PairMaskConfig, PairMaskProblem

_PAIR_LAYOUT_CACHE_SAMPLES = 256


def _copy_layout(device: torch.device, *tables: Sequence[tuple[int, ...]]) -> Tensor:
    fields = [field for table in tables for record in table for field in record]
    # The capture's host allocator pool retains pinned metadata for replay.
    return torch.tensor(fields, device="cpu", dtype=torch.int64, pin_memory=True).to(device=device, non_blocking=True)


@lru_cache(maxsize=256)
def _select_msa_tiles(device: torch.device, max_rows: int, max_tokens: int, total_tokens: int, dtype: torch.dtype):
    problem = MsaMaskProblem(
        max_rows=max(1, max_rows),
        max_tokens=max(1, max_tokens),
        total_tokens=max(1, total_tokens),
        dtype=dtype,
    )
    target = cuda_device_caps_if_needed(device, MSA_MASK_SCHEDULE.target_changes_config(problem))
    config = MSA_MASK_SCHEDULE.resolve(problem, target=target)
    block_tokens = min(config.block_tokens, next_power_of_two(max(1, max_tokens)))
    block_rows = min(config.block_rows, next_power_of_two(max(1, max_rows)))
    # Keep the number of partial results bounded even for very deep MSAs.
    splits = min(64, ceil_div(problem.max_rows, block_rows * 2), max(1, (1 << 17) // problem.total_tokens))
    return block_rows, block_tokens, config.num_warps, splits


def _token_buffer(values: Tensor, shape: tuple[int, ...], total: int, splits: int) -> Tensor:
    if splits == 1:
        return torch.empty(shape, device=values.device, dtype=torch.bool)
    # Atomic OR merges four byte flags per word, including across packed sample boundaries.
    if total % 4:
        out = torch.zeros(ceil_div(total, 4) * 4, device=values.device, dtype=torch.bool)
        # Shrinking changes only the logical shape and keeps the full last word allocated.
        return out.resize_(shape)
    return torch.zeros(shape, device=values.device, dtype=torch.bool)


@lru_cache(maxsize=256)
def _select_pair_config(device: torch.device, max_tokens: int, total_pairs: int, dtype: torch.dtype):
    problem = PairMaskProblem(max_tokens=max(1, max_tokens), total_pairs=max(1, total_pairs), dtype=dtype)
    target = cuda_device_caps_if_needed(device, PAIR_MASK_SCHEDULE.target_changes_config(problem))
    return PAIR_MASK_SCHEDULE.resolve(problem, target=target)


def _any_nested(
    values: Tensor, sizes: list[list[int]], offsets: list[int], token_major: bool, *, pair: bool = False
) -> Tensor:
    max_tokens = max((n for _, n in sizes), default=0)
    if not max_tokens:
        return torch.empty(0, device=values.device, dtype=torch.bool)
    max_rows = max((m for m, n in sizes if n), default=0)
    total_tokens = sum(n for _, n in sizes)
    block_rows, block_tokens, num_warps, splits = _select_msa_tiles(
        values.device, max_rows, max_tokens, total_tokens, values.dtype
    )
    # The inner stride is common to the whole packed buffer. Only the outer stride
    # can depend on a member's extent when both rectangular axes are flattened.
    base_step = values.stride(0)
    inner_stride = values.stride(-1)
    outer_stride = values.stride(-2) if values.ndim > 1 else None
    layout = []
    out_begin = tile_begin = 0
    for (m, n), raw_offset in zip(sizes, offsets, strict=False):
        if n:
            token_tiles = ceil_div(n, block_tokens)
            tile_stop = tile_begin + token_tiles
            stride = outer_stride if outer_stride is not None else (m if token_major else n) * inner_stride
            layout.append((raw_offset * base_step, out_begin, m, n, stride, tile_begin, tile_stop))
            tile_begin = tile_stop
        out_begin += n

    out = _token_buffer(values, (out_begin,), out_begin, splits)
    pair_config = None
    pair_plan = None
    if pair:
        lengths = [n for _, n in sizes]
        total_pairs = sum(n * n for n in lengths)
        pair_config = _select_pair_config(values.device, max_tokens, max(1, total_pairs), torch.bool)
        pair_plan = _pair_layout(lengths, (0, *lengths), 1, pair_config)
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
        inner_stride if token_major else None,
        None if token_major else inner_stride,
        block_rows,
        block_tokens,
        grid_tail=(splits,),
        NESTED=True,
        num_warps=num_warps,
    )
    if pair_plan is None:
        return out
    assert pair_config is not None
    return _launch_pair_nested(out, pair_plan, table[len(layout) * MSA_LAYOUT_FIELDS :], 1, pair_config)


def _build_pair_layout(
    lengths: tuple[int, ...],
    base_offsets: tuple[int, ...],
    config: PairMaskConfig,
) -> tuple[int, int, int, tuple[tuple[int, int, int, int, int], ...]]:
    layout = []
    max_base = out_begin = tile_begin = 0
    for n, base in zip(lengths, base_offsets, strict=False):
        if n > 3_037_000_499:
            raise ValueError("pair_mask_from_token_mask token length overflows int64 square storage")
        if n:
            tile_end = tile_begin + config.tiles(n)
            layout.append((base, out_begin, n, tile_begin, tile_end))
            tile_begin = tile_end
            max_base = max(max_base, base + n)
        out_begin += n * n
    return max_base, out_begin, tile_begin, tuple(layout)


_cached_pair_layout = lru_cache(maxsize=32)(_build_pair_layout)


def _pair_layout(
    lengths: list[int],
    raw_bounds: Sequence[int],
    base_step: int,
    config: PairMaskConfig,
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
    build = _cached_pair_layout if len(lengths) <= _PAIR_LAYOUT_CACHE_SAMPLES else _build_pair_layout
    return build(tuple(lengths), base_tuple, config)


def _launch_pair_nested(
    values: Tensor,
    plan: tuple[int, int, int, tuple[tuple[int, int, int, int, int], ...]],
    table: Tensor | None,
    token_stride: int,
    config: PairMaskConfig,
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
            config.block_rows,
            config.block_cols,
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
        plan = _pair_layout(lengths, bounds, base_step, config)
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
        block_rows, block_tokens, num_warps, splits = _select_msa_tiles(
            msa_mask.device, m, n, batches * n, msa_mask.dtype
        )
        token_tiles = ceil_div(n, block_tokens)
        token_out = _token_buffer(msa_mask, token_shape, batches * n, splits)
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
            grid_tail=(splits,),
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
        tiles_per_batch = config.tiles(n)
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
            config.block_rows,
            config.block_cols,
            wide,
            NESTED=False,
            PREFIX=prefix,
            PREFIX_STRIDES=strides[:-1],
            num_warps=config.num_warps,
        )
        return out
