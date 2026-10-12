# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from functools import lru_cache
from math import prod

import torch
import triton
from torch import Tensor

from oops.core.triton import sum_partial_rows
from oops.runtime import cuda_device_caps_if_needed, cuda_device_context, empty_contiguous
from oops.runtime.cuda import launch_program_tiles

from ..layout import (
    STATS_WIDTH,
    _broadcast_operands,
    _dense_stats_shape,
    _is_signed_integer_weight,
    _output_dtype,
    _work_dtype,
)
from . import kernel
from .nested_layout import _device_table
from .profiles import WEIGHTED_MEAN_BACKWARD_SCHEDULE, WEIGHTED_MEAN_FORWARD_SCHEDULE
from .schedule import WeightedMeanBackwardProblem, WeightedMeanForwardProblem, _adjoint_geometry


@lru_cache(maxsize=256)
def _select_forward_config(device: torch.device, rows: int, n: int, work_double: bool, signed: bool, nested: bool):
    problem = WeightedMeanForwardProblem(
        rows=max(1, rows),
        observations=max(0, n),
        work_double=work_double,
        signed_weights=signed,
        nested=nested,
    )
    target = cuda_device_caps_if_needed(device, WEIGHTED_MEAN_FORWARD_SCHEDULE.target_changes_config(problem))
    return WEIGHTED_MEAN_FORWARD_SCHEDULE.resolve(problem, target=target)


@lru_cache(maxsize=256)
def _select_backward_config(
    device: torch.device, elements: int, repeats: int, work_double: bool, fused_pair: bool, nested: bool
):
    problem = WeightedMeanBackwardProblem(
        elements=max(1, elements),
        repeats=max(1, repeats),
        work_double=work_double,
        fused_pair=fused_pair,
        nested=nested,
    )
    target = cuda_device_caps_if_needed(device, WEIGHTED_MEAN_BACKWARD_SCHEDULE.target_changes_config(problem))
    return WEIGHTED_MEAN_BACKWARD_SCHEDULE.resolve(problem, target=target)


def _backward(
    original_values: Tensor,
    original_weights: Tensor,
    stats: Tensor,
    upstream: Tensor,
    need_values: bool,
    need_weights: bool,
) -> tuple[Tensor | None, Tensor | None]:
    values, weights = _broadcast_operands(original_values, original_weights)
    gx = torch.empty(original_values.shape, device=values.device, dtype=original_values.dtype) if need_values else None
    gw = (
        torch.empty(original_weights.shape, device=weights.device, dtype=original_weights.dtype)
        if need_weights
        else None
    )
    if not (need_values or need_weights) or values.numel() == 0:
        return gx, gw

    stats = stats.resolve_neg().contiguous()
    logical = tuple(values.shape)
    x_shape = (1,) * (len(logical) - original_values.ndim) + tuple(original_values.shape)
    w_shape = (1,) * (len(logical) - original_weights.ndim) + tuple(original_weights.shape)
    collapsed = x_shape[-1] == 1 and logical[-1] != 1
    # A reduction over leading axes visits each logical observation exactly
    # once, so it can also write its partner's unbroadcast gradient directly.
    if gx is not None and gw is not None and not collapsed and (x_shape == logical or w_shape == logical):
        owned = w_shape if x_shape == logical else x_shape
        _launch_dense_backward(values, weights, stats, upstream, gx, gw, owned)
    else:
        if gx is not None:
            _launch_dense_backward(values, weights, stats, upstream, gx, None, x_shape, collapsed=collapsed)
        if gw is not None:
            _launch_dense_backward(values, weights, stats, upstream, None, gw, w_shape)
    return gx, gw


def _reduction_parts(tiles: int, repeats: int, block_r: int, program_budget: int) -> int:
    # The launch budget bounds the work-dtype partials. Limit each output
    # tile to the number of repeat partitions merged in one program.
    return max(1, min(1024, program_budget // tiles, triton.cdiv(repeats, 4 * block_r)))


def _merge_parts(partials: Tensor, output: Tensor, block_o: int, num_warps: int) -> None:
    parts, elements = partials.shape
    block_p = triton.next_power_of_2(parts)
    block_merge = min(block_o, 2048 // block_p)
    sum_partial_rows[(triton.cdiv(elements, block_merge),)](
        partials, output, elements, parts, block_p, block_merge, num_warps=num_warps
    )


def _launch_dense_backward(
    values: Tensor,
    weights: Tensor,
    stats: Tensor,
    upstream: Tensor,
    gx: Tensor | None,
    gw: Tensor | None,
    owned: tuple[int, ...],
    *,
    collapsed: bool = False,
) -> None:
    need_x, need_w = gx is not None, gw is not None
    work_double = stats.dtype is torch.float64
    logical = (*values.shape[:-1], 1) if collapsed else tuple(values.shape)
    elements = prod(owned)
    if elements == 0:
        return
    config = _select_backward_config(
        values.device, elements, prod(logical) // elements, work_double, need_x and need_w, False
    )
    repeated, row_strides, elements, repeats, block_r, block_o = _adjoint_geometry(
        logical, owned, config.max_block_output, config.max_block_repeats, config.tile_budget
    )
    tiles = triton.cdiv(elements, block_o)
    parts = _reduction_parts(tiles, repeats, block_r, config.reduction_programs)
    partials = stats.new_empty((parts, elements)) if parts > 1 else None
    direct_x = gx is not None and gx.numel() != elements
    direct_w = gw is not None and gw.numel() != elements
    target = None
    if partials is not None:
        if need_x and not direct_x:
            target, gx = gx, partials
        else:
            target, gw = gw, partials
    with cuda_device_context(values.device):
        launch_program_tiles(
            kernel.weighted_mean_backward,
            tiles,
            values,
            weights,
            stats,
            upstream,
            stats if gx is None else gx,
            stats if gw is None else gw,
            stats,
            tiles,
            elements,
            values.stride(),
            weights.stride(),
            (*upstream.stride(), 0),
            owned,
            repeated,
            row_strides,
            repeats,
            work_double,
            need_x,
            need_w,
            direct_x,
            direct_w,
            collapsed,
            False,
            elements == owned[-1],
            0,
            0,
            values.is_neg(),
            weights.is_neg(),
            upstream.is_neg(),
            block_r,
            block_o,
            parts,
            grid_tail=(parts,),
            num_warps=config.num_warps,
        )
        if partials is not None:
            assert target is not None
            _merge_parts(partials, target, block_o, config.num_warps)


def _grouped_adjoint(
    values: Tensor,
    weights: Tensor,
    stats: Tensor,
    upstream: Tensor,
    xs: tuple[Tensor, ...],
    ws: tuple[Tensor, ...],
    states: tuple[Tensor, ...],
    upstreams: tuple[Tensor, ...],
    order: list[int],
    offsets: Tensor | None,
    rank: int,
    *,
    for_values: bool,
) -> Tensor:
    target = values if for_values else weights
    output = torch.empty(target.shape, dtype=target.dtype, device=target.device)
    elements = output.numel()
    if not elements:
        return output

    shared = offsets is None and (target.ndim <= rank or target.shape[0] == 1)
    records = []
    base = 0
    largest_repeat = 1
    state_rank = states[0].ndim
    axes = (
        (*range(state_rank - len(order)), *(axis + state_rank - len(order) for axis in order))
        if order
        else tuple(range(state_rank))
    )
    bases = (values.storage_offset(), weights.storage_offset(), stats.storage_offset(), upstream.storage_offset())
    for x, w, state, seed in zip(xs, ws, states, upstreams, strict=True):
        source = x if for_values else w
        count = source.numel()
        if not shared and count == 0:
            continue
        owned = (1,) * (state_rank - source.ndim) + tuple(source.shape)
        observations = x.shape[-1] if x.ndim else 1
        if observations == 1 and w.ndim:
            observations = w.shape[-1]
        shape = (*seed.shape, observations)
        collapsed = for_values and owned[-1] == 1 and shape[-1] > 0
        repeat = [extent if amount == 1 else 1 for extent, amount in zip(shape, owned, strict=True)]
        if collapsed:
            repeat[-1] = 1
        repeats = prod(repeat)
        if shared and repeats == 0:
            continue
        strides = []
        for view in (x, w):
            padded = (0,) * (state_rank - view.ndim) + tuple(
                0 if size == 1 else stride for size, stride in zip(view.shape, view.stride(), strict=True)
            )
            strides.append(padded)
        strides.extend(((*state.stride()[:-1], 0), (*seed.stride(), 0)))
        rel_offsets = tuple(v.storage_offset() - start for v, start in zip((x, w, state, seed), bases, strict=True))
        fields = tuple(field[axis] for field in (owned, repeat, *strides) for axis in axes)
        records.append((count, 0 if shared else base, repeats, int(collapsed), *rel_offsets, *fields))
        if not shared:
            base += count
        largest_repeat = max(largest_repeat, max(1, repeats))

    if not records:
        output.zero_()
        return output

    work_double = stats.dtype is torch.float64
    config = _select_backward_config(values.device, elements, largest_repeat, work_double, False, True)
    *_, block_r, block_o = _adjoint_geometry(
        (largest_repeat, elements),
        (1, elements),
        config.max_block_output,
        config.max_block_repeats,
        config.tile_budget,
    )
    rows = []
    if shared:
        tiles = triton.cdiv(elements, block_o)
        for record in records:
            rows.append((tiles, *record))
    else:
        tiles = 0
        for record in records:
            tiles += triton.cdiv(record[0], block_o)
            rows.append((tiles, *record))

    parts = _reduction_parts(tiles, largest_repeat, block_r, config.reduction_programs)
    target = stats.new_empty((parts, elements)) if parts > 1 else output
    placeholder = stats
    with cuda_device_context(values.device):
        table = _device_table(rows, values.device)
        launch_program_tiles(
            kernel.weighted_mean_backward,
            tiles,
            values,
            weights,
            stats,
            upstream,
            target if for_values else placeholder,
            placeholder if for_values else target,
            table,
            tiles,
            elements,
            (),
            (),
            (),
            (),
            (),
            (),
            1,
            work_double,
            for_values,
            not for_values,
            False,
            False,
            False,
            True,
            shared,
            len(rows),
            state_rank,
            values.is_neg(),
            weights.is_neg(),
            upstream.is_neg(),
            block_r,
            block_o,
            parts,
            grid_tail=(parts,),
            num_warps=config.num_warps,
        )
        if parts > 1:
            _merge_parts(target, output, block_o, config.num_warps)
    return output


def _grouped_forward(
    values: Tensor,
    weights: Tensor,
    samples: list[tuple[Tensor, Tensor]],
    order: tuple[int, ...],
    ragged_rank: int,
    prefix: list[int],
    save_stats: bool,
) -> tuple[Tensor, Tensor | None]:
    records = []
    rows = packed_rows = longest = 0
    for x, w in samples:
        shape = tuple(x.shape[:-1])
        packed_rows += prod(shape[axis] for axis in order[:ragged_rank])
        sample_rows = prod(shape)
        if sample_rows == 0:
            continue
        rows += sample_rows
        longest = max(longest, x.shape[-1])
        records.append(
            (
                int(rows),
                int(x.storage_offset() - values.storage_offset()),
                int(w.storage_offset() - weights.storage_offset()),
                int(x.shape[-1]),
                int(x.stride(-1)),
                int(w.stride(-1)),
                *(int(shape[axis]) for axis in order),
                *(int(x.stride(axis)) for axis in order),
                *(int(w.stride(axis)) for axis in order),
            )
        )
    return _forward(values, weights, (packed_rows, *prefix), longest, save_stats, records=records, rank=len(order) + 1)


def _forward(
    values: Tensor,
    weights: Tensor,
    shape: tuple[int, ...],
    n: int,
    save_stats: bool,
    *,
    records: list[tuple[int, ...]] | None = None,
    rank: int = 0,
) -> tuple[Tensor, Tensor | None]:
    rows = prod(shape)
    dtype = _output_dtype(values, weights)
    work = _work_dtype(values, weights)
    allocate = empty_contiguous if rows == 0 else torch.empty
    output = allocate(shape, device=values.device, dtype=dtype)
    stats = None
    if save_stats:
        state_shape = _dense_stats_shape(values.shape, rows=rows) if records is None else (*shape, STATS_WIDTH)
        stats = allocate(state_shape, device=values.device, dtype=work)
    if rows == 0:
        return output, stats

    work_double = work is torch.float64
    signed = _is_signed_integer_weight(weights)
    nested = records is not None
    config = _select_forward_config(values.device, rows, n, work_double, signed, nested)
    block = min(triton.next_power_of_2(max(1, n)), config.max_block_observations)
    block_rows = min(triton.next_power_of_2(rows), max(1, config.tile_budget // block))
    save_stats_live = stats is not None and stats.numel() > 0
    with cuda_device_context(values.device):
        table = output if records is None else _device_table(records, values.device)
        samples = 0 if records is None else len(records)
        launch_program_tiles(
            kernel.weighted_mean_forward,
            triton.cdiv(rows, block_rows),
            values,
            weights,
            output,
            output if stats is None else stats,
            table,
            rows,
            n if records is None else 0,
            shape if records is None else (),
            values.stride() if records is None else (),
            weights.stride() if records is None else (),
            work_double,
            signed,
            save_stats_live,
            nested,
            samples,
            rank,
            values.is_neg(),
            weights.is_neg(),
            block,
            block_rows,
            num_warps=config.num_warps,
        )
    return output, stats
