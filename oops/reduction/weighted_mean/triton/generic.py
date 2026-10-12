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
from torch import Tensor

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
    value_broadcast = need_values and values.shape != original_values.shape
    weight_broadcast = need_weights and weights.shape != original_weights.shape
    gx = torch.empty(original_values.shape, device=values.device, dtype=original_values.dtype) if need_values else None
    gw = (
        torch.empty(original_weights.shape, device=weights.device, dtype=original_weights.dtype)
        if need_weights
        else None
    )
    if not (need_values or need_weights) or values.numel() == 0:
        return gx, gw

    stats = stats.resolve_neg().contiguous()
    work_double = stats.dtype is torch.float64
    if not value_broadcast and not weight_broadcast:
        _launch_dense_backward(
            values,
            weights,
            stats,
            upstream,
            gx,
            gw,
            tuple(values.shape),
            need_values,
            need_weights,
            collapsed=False,
            work_double=work_double,
        )
        return gx, gw

    if need_values:
        assert gx is not None
        logical = tuple(values.shape)
        owned = (1,) * (len(logical) - original_values.ndim) + tuple(original_values.shape)
        collapsed = owned[-1] == 1
        if collapsed:
            logical = (*logical[:-1], 1)
        _launch_dense_backward(
            values,
            weights,
            stats,
            upstream,
            gx,
            None,
            owned,
            True,
            False,
            collapsed=collapsed,
            work_double=work_double,
            logical_override=logical,
        )
    if need_weights:
        assert gw is not None
        logical = tuple(values.shape)
        owned = (1,) * (len(logical) - original_weights.ndim) + tuple(original_weights.shape)
        _launch_dense_backward(
            values,
            weights,
            stats,
            upstream,
            None,
            gw,
            owned,
            False,
            True,
            collapsed=False,
            work_double=work_double,
            logical_override=logical,
        )
    return gx, gw


def _launch_dense_backward(
    values: Tensor,
    weights: Tensor,
    stats: Tensor,
    upstream: Tensor,
    gx: Tensor | None,
    gw: Tensor | None,
    owned: tuple[int, ...],
    need_x: bool,
    need_w: bool,
    *,
    collapsed: bool,
    work_double: bool,
    logical_override: tuple[int, ...] | None = None,
) -> None:
    logical = tuple(values.shape) if logical_override is None else logical_override
    elements = prod(owned)
    if elements == 0:
        return
    repeats_probe = prod(full if count == 1 else 1 for full, count in zip(logical, owned, strict=True))
    config = _select_backward_config(
        values.device, elements, max(1, repeats_probe), work_double, need_x and need_w, False
    )
    repeated, logical_strides, elements, repeats, block_r, block_o = _adjoint_geometry(
        logical, owned, config.max_block_output, config.max_block_repeats, config.tile_budget
    )
    tiles = triton.cdiv(elements, block_o)
    placeholder = stats
    with cuda_device_context(values.device):
        launch_program_tiles(
            kernel.weighted_mean_backward,
            tiles,
            values,
            weights,
            stats,
            upstream,
            placeholder if gx is None else gx,
            placeholder if gw is None else gw,
            placeholder,
            tiles,
            elements,
            logical[-1],
            logical[:-1],
            values.stride(),
            weights.stride(),
            upstream.stride(),
            owned,
            repeated,
            logical_strides,
            repeats,
            work_double,
            need_x,
            need_w,
            collapsed,
            False,
            False,
            0,
            0,
            values.is_neg(),
            weights.is_neg(),
            upstream.is_neg(),
            block_r,
            block_o,
            num_warps=config.num_warps,
        )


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
            output if for_values else placeholder,
            placeholder if for_values else output,
            table,
            tiles,
            elements,
            1,
            (),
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
            True,
            shared,
            len(rows),
            state_rank,
            values.is_neg(),
            weights.is_neg(),
            upstream.is_neg(),
            block_r,
            block_o,
            num_warps=config.num_warps,
        )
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
    save_stats_live = stats is not None and stats.numel() > 0
    with cuda_device_context(values.device):
        table = output if records is None else _device_table(records, values.device)
        samples = 0 if records is None else len(records)
        launch_program_tiles(
            kernel.weighted_mean_forward,
            rows,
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
            num_warps=config.num_warps,
        )
    return output, stats
