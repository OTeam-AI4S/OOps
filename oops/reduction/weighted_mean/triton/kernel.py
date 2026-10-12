# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import triton
import triton.language as tl

from oops.core.triton import negate_float_bits, paged_program_id, row_offset

from ..layout import STATS_WIDTH
from .nested_layout import _packed_row, _sample_record

STAT_FIELDS = tl.constexpr(STATS_WIDTH)


@triton.jit
def _stats_row_offset(row):
    return row.to(tl.int64) * STAT_FIELDS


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
def _tile_terms(
    x_ptr,
    w_ptr,
    tile,
    live_rows,
    observations,
    x_stride,
    w_stride,
    SIGNED: tl.constexpr,
    WORK: tl.constexpr,
    BLOCK: tl.constexpr,
    NEGATIVE_X: tl.constexpr,
    NEGATIVE_W: tl.constexpr,
):
    index = tl.cast(tile, tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    active = live_rows[:, None] & (index[None, :] < observations)
    x = _load_maybe_negated(x_ptr + index * x_stride, active, NEGATIVE_X).to(WORK)
    raw_weight = _load_maybe_negated(w_ptr + index * w_stride, active, NEGATIVE_W)
    w = raw_weight.to(WORK)
    x = tl.where((w == 0) & ((tl.abs(x) == float("inf")) | (x != x)), 0.0, x)
    return x * w, raw_weight.to(tl.int64) if SIGNED else w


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
    BLOCK_ROWS: tl.constexpr,
    program_start=None,
):
    first = paged_program_id(program_start) * BLOCK_ROWS
    row = first + tl.arange(0, BLOCK_ROWS).to(tl.int64)
    live = row < ROWS
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    if NESTED:
        x_start, w_start, lengths, x_strides, w_strides = _packed_row(RECORDS, tl.where(live, row, 0), SAMPLES, RANK)
        observations = lengths[:, None]
        xs = x_strides[:, None]
        ws = w_strides[:, None]
        tiles = tl.cdiv(tl.max(lengths, 0), BLOCK)
    else:
        x_start = row_offset(row, SHAPE, XS)
        w_start = row_offset(row, SHAPE, WS)
        observations = tl.cast(N, tl.int64)
        xs = tl.cast(XS[-1], tl.int64)
        ws = tl.cast(WS[-1], tl.int64)
        tiles = tl.cdiv(N, BLOCK)
    x_ptr = X + x_start[:, None]
    w_ptr = W + w_start[:, None]
    # Accumulate columns across tiles and reduce each row just once.
    n = tl.full((BLOCK_ROWS, BLOCK), 0.0, work)
    d = tl.full((BLOCK_ROWS, BLOCK), 0, tl.int64 if SIGNED else work)
    for tile in range(0, tiles):
        next_n, next_d = _tile_terms(
            x_ptr, w_ptr, tile, live, observations, xs, ws, SIGNED, work, BLOCK, NEGATIVE_X, NEGATIVE_W
        )
        n += next_n
        d += next_d

    n = tl.sum(n, 1)
    d_work = tl.sum(d, 1).to(work)
    mean = n / tl.where(d_work != 0, d_work, 1.0)
    tl.store(OUT + row, tl.where(d_work != 0, mean, float("nan")), live)
    if SAVE_STATS:
        stats_offset = _stats_row_offset(row)
        tl.store(STATS + stats_offset, mean, live)
        tl.store(STATS + stats_offset + 1, d_work, live)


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
    row_live=None,
):
    state_mask = live if row_live is None else row_live
    seed = _load_maybe_negated(UPSTREAM + upstream_offset, state_mask, NEGATIVE_UPSTREAM).to(WORK)
    d = tl.load(STATS + stats_offset + 1, state_mask, 0).to(WORK)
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
            mean = tl.load(STATS + stats_offset, state_mask, 0).to(WORK)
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
    PARTS: tl.constexpr,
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
    part = tl.program_id(1).to(tl.int64) if PARTS > 1 else 0
    for rep_tile in range(part, rep_tiles, PARTS):
        rep = tl.cast(rep_tile, tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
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
    XS: tl.constexpr,
    WS: tl.constexpr,
    US: tl.constexpr,
    OWNED: tl.constexpr,
    REPEATED: tl.constexpr,
    ROW_STRIDES: tl.constexpr,
    REPEATS: tl.constexpr,
    DOUBLE: tl.constexpr,
    NEED_X: tl.constexpr,
    NEED_W: tl.constexpr,
    DIRECT_X: tl.constexpr,
    DIRECT_W: tl.constexpr,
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
    PARTS: tl.constexpr,
    program_start=None,
):
    tile = paged_program_id(program_start)
    if tile >= TILES:
        return
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    part = tl.program_id(1).to(tl.int64) if PARTS > 1 else 0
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
                    PARTS,
                    work,
                )
            output_offset = slot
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
                PARTS,
                work,
            )
        offset = part * OUTPUT_ELEMENTS + output_offset
        if NEED_X:
            tl.store(GX + offset, tl.sum(total, 0), slot_live)
        if NEED_W:
            tl.store(GW + offset, tl.sum(total, 0), slot_live)
    else:
        slot = tile * BLOCK_O + tl.arange(0, BLOCK_O).to(tl.int64)
        slot_live = slot < OUTPUT_ELEMENTS
        if SHARED_TARGET:
            x_base = slot * XS[-1]
            w_base = slot * WS[-1]
        else:
            x_base = row_offset(slot, OWNED, XS)
            w_base = row_offset(slot, OWNED, WS)
            row_base = row_offset(slot, OWNED, ROW_STRIDES)
            u_base = row_offset(slot, OWNED, US)
        if NEED_X and not DIRECT_X:
            acc_x = tl.full((BLOCK_R, BLOCK_O), 0.0, work)
        if NEED_W and not DIRECT_W:
            acc_w = tl.full((BLOCK_R, BLOCK_O), 0.0, work)
        rep_tiles: tl.constexpr = tl.cdiv(REPEATS, BLOCK_R)
        for rep_tile in range(part, rep_tiles, PARTS):
            rep = tl.cast(rep_tile, tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
            live = slot_live[None, :] & (rep[:, None] < REPEATS)
            x_off = x_base[None, :] + row_offset(rep, REPEATED, XS)[:, None]
            w_off = w_base[None, :] + row_offset(rep, REPEATED, WS)[:, None]
            row = row_offset(rep, REPEATED, ROW_STRIDES)[:, None]
            u_off = row_offset(rep, REPEATED, US)[:, None]
            row_live = None
            if SHARED_TARGET:
                # A coefficient vector shared by every row only needs one
                # mean, denominator and cotangent load per repeated row.
                row_live = (rep < REPEATS)[:, None]
            else:
                row += row_base[None, :]
                u_off += u_base[None, :]
            s_off = _stats_row_offset(row)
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
                row_live,
            )
            if DIRECT_X or DIRECT_W:
                observation = slot if SHARED_TARGET else slot % OWNED[-1]
                output = row * OWNED[-1] + observation[None, :]
            if DIRECT_X:
                tl.store(GX + output, gx_term, live)
            elif NEED_X:
                acc_x += gx_term
            if DIRECT_W:
                tl.store(GW + output, gw_term, live)
            elif NEED_W:
                acc_w += gw_term
        offset = part * OUTPUT_ELEMENTS + slot
        if NEED_X and not DIRECT_X:
            tl.store(GX + offset, tl.sum(acc_x, 0), slot_live)
        if NEED_W and not DIRECT_W:
            tl.store(GW + offset, tl.sum(acc_w, 0), slot_live)
