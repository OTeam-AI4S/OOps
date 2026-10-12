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

import triton
import triton.language as tl

from oops.core.triton import negate_float_bits, paged_program_id

from ..layout import STATS_WIDTH
from .nested_layout import _packed_row, _sample_record

STAT_FIELDS = tl.constexpr(STATS_WIDTH)


@triton.jit
def _stats_row_offset(row):
    return row.to(tl.int64) * STAT_FIELDS


@triton.jit
def _row_offset(row, SHAPE: tl.constexpr, STRIDES: tl.constexpr):
    offset = tl.full(row.shape, 0, tl.int64)
    for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
        offset += (row % SHAPE[axis]).to(tl.int64) * STRIDES[axis]
        row //= SHAPE[axis]
    return offset


@triton.jit
def _load_maybe_negated(ptr, mask, NEGATIVE: tl.constexpr):
    value = tl.load(ptr, mask, 0)
    if NEGATIVE:
        if value.dtype.is_floating():
            value = negate_float_bits(value)
        else:
            value = (-value).to(value.dtype)
    return value


@triton.jit
def _tile_statistics(
    x_ptr,
    w_ptr,
    tile,
    observations,
    x_stride,
    w_stride,
    SIGNED: tl.constexpr,
    WORK: tl.constexpr,
    BLOCK: tl.constexpr,
    NEGATIVE_X: tl.constexpr,
    NEGATIVE_W: tl.constexpr,
):
    index = tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    active = index < observations
    x = _load_maybe_negated(x_ptr + index * x_stride, active, NEGATIVE_X).to(WORK)
    raw_weight = _load_maybe_negated(w_ptr + index * w_stride, active, NEGATIVE_W)
    w = raw_weight.to(WORK)
    x = tl.where((w == 0) & ((tl.abs(x) == float("inf")) | (x != x)), 0.0, x)
    n = tl.sum(x * w, 0)
    if SIGNED:
        d = tl.sum(raw_weight, 0, dtype=tl.int64)
    else:
        d = tl.sum(w, 0)
    return n, d


@triton.jit(do_not_specialize=("ROWS", "program_start"))
def weighted_mean_forward(
    X,
    W,
    OUT,
    STATS,
    RECORDS,
    ROWS,
    N: tl.constexpr,
    SHAPE: tl.constexpr,
    XS: tl.constexpr,
    WS: tl.constexpr,
    DOUBLE: tl.constexpr,
    SIGNED: tl.constexpr,
    SAVE_STATS: tl.constexpr,
    NESTED: tl.constexpr,
    SAMPLES: tl.constexpr,
    RANK: tl.constexpr,
    NEGATIVE_X: tl.constexpr,
    NEGATIVE_W: tl.constexpr,
    BLOCK: tl.constexpr,
    program_start=None,
):
    row = paged_program_id(program_start)
    if row >= ROWS:
        return
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    if NESTED:
        x_start, w_start, observations, xs, ws = _packed_row(RECORDS, row, SAMPLES, RANK)
        x_ptr, w_ptr = X + x_start, W + w_start
    else:
        x_ptr = X + _row_offset(row, SHAPE, XS)
        w_ptr = W + _row_offset(row, SHAPE, WS)
        observations = tl.cast(N, tl.int64)
        xs = tl.cast(XS[-1], tl.int64)
        ws = tl.cast(WS[-1], tl.int64)

    n = tl.full((), 0.0, work)
    d = tl.full((), 0, tl.int64 if SIGNED else work)
    tiles = tl.cdiv(observations, BLOCK)
    for tile in range(0, tiles):
        next_n, next_d = _tile_statistics(
            x_ptr, w_ptr, tile, observations, xs, ws, SIGNED, work, BLOCK, NEGATIVE_X, NEGATIVE_W
        )
        n += next_n
        d += next_d

    if SIGNED:
        d_work = d.to(work)
    else:
        d_work = d
    mean = n / tl.where(d_work != 0, d_work, 1.0)
    tl.store(OUT + row, tl.where(d_work != 0, mean, float("nan")))
    if SAVE_STATS:
        stats_offset = _stats_row_offset(row)
        tl.store(STATS + stats_offset, mean)
        tl.store(STATS + stats_offset + 1, d_work)


@triton.jit
def _adjoint_at(
    X,
    W,
    STATS,
    UPSTREAM,
    x_offset,
    weight_offset,
    stats_offset,
    upstream_offset,
    live,
    NEED_X: tl.constexpr,
    NEED_W: tl.constexpr,
    COLLAPSED: tl.constexpr,
    NEGATIVE_X: tl.constexpr,
    NEGATIVE_W: tl.constexpr,
    NEGATIVE_UPSTREAM: tl.constexpr,
    WORK: tl.constexpr,
):
    seed = _load_maybe_negated(UPSTREAM + upstream_offset, live, NEGATIVE_UPSTREAM).to(WORK)
    d = tl.load(STATS + stats_offset + 1, live, 0).to(WORK)
    present = live & (d != 0)
    denom = tl.where(present, d, 1.0)
    gx = tl.full(live.shape, 0.0, WORK)
    gw = tl.full(live.shape, 0.0, WORK)
    if COLLAPSED:
        if NEED_X:
            gx = tl.where(present, seed, 0.0)
    else:
        w = _load_maybe_negated(W + weight_offset, live, NEGATIVE_W).to(WORK)
        if NEED_X:
            gx = tl.where(present & (w != 0), seed * (w / denom), 0.0)
        if NEED_W:
            x = _load_maybe_negated(X + x_offset, live, NEGATIVE_X).to(WORK)
            x = tl.where((w == 0) & ((tl.abs(x) == float("inf")) | (x != x)), 0.0, x)
            mean = tl.load(STATS + stats_offset, live, 0).to(WORK)
            gw = tl.where(present, seed * ((x - mean) / denom), 0.0)
    return gx, gw


@triton.jit
def _nested_offsets(index, sizes, strides, RANK: tl.constexpr):
    x = tl.full(index.shape, 0, tl.int64)
    w, s, u = x, x, x
    for axis in tl.static_range(RANK - 1, -1, -1):
        if axis == 0:
            coord = index
        else:
            extent = tl.load(sizes + axis)
            coord = index % extent
            index //= extent
        x += coord * tl.load(strides + axis)
        w += coord * tl.load(strides + RANK + axis)
        s += coord * tl.load(strides + 2 * RANK + axis)
        u += coord * tl.load(strides + 3 * RANK + axis)
    return x, w, s, u


@triton.jit
def _accumulate_nested_record(
    X,
    W,
    STATS,
    UPSTREAM,
    entry,
    slot,
    slot_live,
    RANK: tl.constexpr,
    NEED_X: tl.constexpr,
    NEED_W: tl.constexpr,
    NEGATIVE_X: tl.constexpr,
    NEGATIVE_W: tl.constexpr,
    NEGATIVE_UPSTREAM: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_O: tl.constexpr,
    WORK: tl.constexpr,
):
    repeats = tl.load(entry + 3)
    is_collapsed = tl.load(entry + 4) != 0
    xo, wo = tl.load(entry + 5), tl.load(entry + 6)
    so, uo = tl.load(entry + 7), tl.load(entry + 8)
    layout = entry + 9
    dx, dw, ds, du = _nested_offsets(slot, layout, layout + 2 * RANK, RANK)
    xo, wo, so, uo = xo + dx, wo + dw, so + ds, uo + du

    total = tl.full((BLOCK_R, BLOCK_O), 0.0, WORK)
    rep_tiles = tl.cdiv(repeats, BLOCK_R)
    for rep_tile in range(0, rep_tiles):
        rep = rep_tile * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        live = (rep[:, None] < repeats) & slot_live[None, :]
        rx, rw, rs, ru = _nested_offsets(rep, layout + RANK, layout + 2 * RANK, RANK)
        state = so[None, :] + rs[:, None]
        seed_off = uo[None, :] + ru[:, None]
        weight_off = wo[None, :] + rw[:, None]
        if NEED_X:
            seed = _load_maybe_negated(UPSTREAM + seed_off, live, NEGATIVE_UPSTREAM).to(WORK)
            d = tl.load(STATS + state + 1, live, 0).to(WORK)
            present = live & (d != 0)
            w = _load_maybe_negated(W + weight_off, present & ~is_collapsed, NEGATIVE_W).to(WORK)
            denom = tl.where(present, d, 1.0)
            standard_gx = tl.where(present & (w != 0), seed * (w / denom), 0.0)
            total += tl.where(is_collapsed, tl.where(present, seed, 0.0), standard_gx)
        if NEED_W:
            _, gw = _adjoint_at(
                X,
                W,
                STATS,
                UPSTREAM,
                xo[None, :] + rx[:, None],
                weight_off,
                state,
                seed_off,
                live,
                False,
                True,
                False,
                NEGATIVE_X,
                NEGATIVE_W,
                NEGATIVE_UPSTREAM,
                WORK,
            )
            total += gw
    return total


@triton.jit(do_not_specialize=("TILES", "OUTPUT_ELEMENTS", "program_start"))
def weighted_mean_backward(
    X,
    W,
    STATS,
    UPSTREAM,
    GX,
    GW,
    RECORDS,
    TILES,
    OUTPUT_ELEMENTS,
    N: tl.constexpr,
    SHAPE: tl.constexpr,
    XS: tl.constexpr,
    WS: tl.constexpr,
    US: tl.constexpr,
    OWNED: tl.constexpr,
    REPEATED: tl.constexpr,
    LOGICAL_STRIDES: tl.constexpr,
    REPEATS: tl.constexpr,
    DOUBLE: tl.constexpr,
    NEED_X: tl.constexpr,
    NEED_W: tl.constexpr,
    COLLAPSED: tl.constexpr,
    NESTED: tl.constexpr,
    SHARED_TARGET: tl.constexpr,
    SAMPLES: tl.constexpr,
    RANK: tl.constexpr,
    NEGATIVE_X: tl.constexpr,
    NEGATIVE_W: tl.constexpr,
    NEGATIVE_UPSTREAM: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_O: tl.constexpr,
    program_start=None,
):
    tile = paged_program_id(program_start)
    if tile >= TILES:
        return
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    if NESTED:
        record_width: tl.constexpr = 9 + 6 * RANK
        if SHARED_TARGET:
            slot = tile * BLOCK_O + tl.arange(0, BLOCK_O).to(tl.int64)
            slot_live = slot < OUTPUT_ELEMENTS
            total = tl.full((BLOCK_R, BLOCK_O), 0.0, work)
            for sample_idx in range(0, SAMPLES):
                entry = RECORDS + sample_idx * record_width
                total += _accumulate_nested_record(
                    X,
                    W,
                    STATS,
                    UPSTREAM,
                    entry,
                    slot,
                    slot_live,
                    RANK,
                    NEED_X,
                    NEED_W,
                    NEGATIVE_X,
                    NEGATIVE_W,
                    NEGATIVE_UPSTREAM,
                    BLOCK_R,
                    BLOCK_O,
                    work,
                )
            if NEED_X:
                tl.store(GX + slot, tl.sum(total, 0), slot_live)
            if NEED_W:
                tl.store(GW + slot, tl.sum(total, 0), slot_live)
        else:
            entry, prev_tiles = _sample_record(RECORDS, tile, SAMPLES, record_width)
            slot = (tile - prev_tiles) * BLOCK_O + tl.arange(0, BLOCK_O).to(tl.int64)
            count = tl.load(entry + 1)
            output_offset = tl.load(entry + 2) + slot
            slot_live = slot < count
            total = _accumulate_nested_record(
                X,
                W,
                STATS,
                UPSTREAM,
                entry,
                slot,
                slot_live,
                RANK,
                NEED_X,
                NEED_W,
                NEGATIVE_X,
                NEGATIVE_W,
                NEGATIVE_UPSTREAM,
                BLOCK_R,
                BLOCK_O,
                work,
            )
            if NEED_X:
                tl.store(GX + output_offset, tl.sum(total, 0), slot_live)
            if NEED_W:
                tl.store(GW + output_offset, tl.sum(total, 0), slot_live)
    else:
        slot = tile * BLOCK_O + tl.arange(0, BLOCK_O).to(tl.int64)
        slot_live = slot < OUTPUT_ELEMENTS
        base = _row_offset(slot, OWNED, LOGICAL_STRIDES)
        if NEED_X:
            acc_x = tl.full((BLOCK_R, BLOCK_O), 0.0, work)
        if NEED_W:
            acc_w = tl.full((BLOCK_R, BLOCK_O), 0.0, work)
        rep_tiles: tl.constexpr = tl.cdiv(REPEATS, BLOCK_R)
        for rep_tile in range(0, rep_tiles):
            rep = rep_tile * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
            logical = base[None, :] + _row_offset(rep, REPEATED, LOGICAL_STRIDES)[:, None]
            live = slot_live[None, :] & (rep[:, None] < REPEATS)
            row = logical // N
            col = logical % N
            x_off = _row_offset(row, SHAPE, XS) + col * XS[-1]
            w_off = _row_offset(row, SHAPE, WS) + col * WS[-1]
            s_off = _stats_row_offset(row)
            u_off = _row_offset(row, SHAPE, US)
            gx_term, gw_term = _adjoint_at(
                X,
                W,
                STATS,
                UPSTREAM,
                x_off,
                w_off,
                s_off,
                u_off,
                live,
                NEED_X,
                NEED_W,
                COLLAPSED,
                NEGATIVE_X,
                NEGATIVE_W,
                NEGATIVE_UPSTREAM,
                work,
            )
            if NEED_X:
                acc_x += gx_term
            if NEED_W:
                acc_w += gw_term
        if NEED_X:
            tl.store(GX + slot, tl.sum(acc_x, 0), slot_live)
        if NEED_W:
            tl.store(GW + slot, tl.sum(acc_w, 0), slot_live)
