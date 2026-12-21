# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import triton
import triton.language as tl

from oops.core.triton import atomic_add_gradient, negate_float_bits


@triton.jit
def load_xyz(pointer, base, channel_stride, active, NEGATE: tl.constexpr, WORK: tl.constexpr):
    step = tl.cast(channel_stride, tl.int64)
    dtype: tl.constexpr = pointer.dtype.element_ty
    if dtype.primitive_bitwidth == 16 and step == 1:
        # Three adjacent halfwords contain one aligned pair. Read xy or yz and
        # the remaining scalar, never a fourth component outside the row.
        address = pointer + base
        odd = ((address.to(tl.uint64) >> 1) & 1).to(tl.int32)
        pair = tl.load((address + odd).to(tl.pointer_type(tl.uint32)), active, 0)
        single = tl.load(address + 2 * (1 - odd), active, 0.0)
        low = pair.to(tl.uint16).to(dtype, bitcast=True)
        high = (pair >> 16).to(tl.uint16).to(dtype, bitcast=True)
        x = tl.where(odd == 0, low, single)
        y = tl.where(odd == 0, high, low)
        z = tl.where(odd == 0, single, high)
    else:
        x = tl.load(pointer + base, active, 0.0)
        y = tl.load(pointer + base + step, active, 0.0)
        z = tl.load(pointer + base + 2 * step, active, 0.0)
    if NEGATE:
        x = negate_float_bits(x)
        y = negate_float_bits(y)
        z = negate_float_bits(z)
    return x.to(WORK), y.to(WORK), z.to(WORK)


@triton.jit
def _multiplicity(atom, active, sample):
    endpoint = tl.gather(atom, sample, 1)
    return tl.sum((active & (atom == endpoint)).to(tl.int32), 1)[:, None]


@triton.jit
def _coalesce(atom, active, lane, grad_x, grad_y, grad_z, COALESCE: tl.constexpr):
    first = tl.min(tl.where(active, lane, 31), 1)[:, None]
    count = _multiplicity(atom, active, first)
    if COALESCE == "repeated":
        # A run can occupy the middle of a warp without either boundary lane.
        last = tl.max(tl.where(active, lane, 0), 1)[:, None]
        middle = (first + last) // 2
        last_count = _multiplicity(atom, active, last)
        middle_count = _multiplicity(atom, active, middle)
        winner = tl.where(last_count > count, last, first)
        count = tl.maximum(last_count, count)
        winner = tl.where(middle_count > count, middle, winner)
        shared = tl.maximum(count, middle_count) > 1
    else:
        winner = first
        shared = (count > 1) & (count == tl.sum(active.to(tl.int32), 1)[:, None])
    matches = active & (atom == tl.gather(atom, winner, 1)) & shared
    # Only active edges contribute. The lane receiving the sum can itself be masked.
    leader = (lane == winner) & shared
    active = (active & ~matches) | leader
    grad_x = tl.where(leader, tl.sum(tl.where(matches, grad_x, 0.0), 1)[:, None], grad_x)
    grad_y = tl.where(leader, tl.sum(tl.where(matches, grad_y, 0.0), 1)[:, None], grad_y)
    grad_z = tl.where(leader, tl.sum(tl.where(matches, grad_z, 0.0), 1)[:, None], grad_z)
    return active, grad_x, grad_y, grad_z


@triton.jit
def store_xyz(bank, atom, active, grad_x, grad_y, grad_z, ATOMIC: tl.constexpr = False, COALESCE: tl.constexpr = None):
    shape: tl.constexpr = (atom.shape[0] // 32, 32)
    lane = tl.arange(0, 32)[None, :]
    atom = tl.reshape(atom, shape)
    active = tl.reshape(active, shape)
    grad_x = tl.reshape(grad_x, shape)
    grad_y = tl.reshape(grad_y, shape)
    grad_z = tl.reshape(grad_z, shape)
    if COALESCE is not None:
        active, grad_x, grad_y, grad_z = _coalesce(atom, active, lane, grad_x, grad_y, grad_z, COALESCE)

    # Redistribute 32 xyz triples into three groups of 32 consecutive components.
    # Neighboring lanes then update the same memory sector even for random atoms.
    row = tl.where(active, atom, -1)
    for part in tl.static_range(3):
        slot = lane + part * 32
        channel = slot % 3
        source = tl.broadcast_to(slot // 3, shape)
        index = tl.gather(row, source, 1)
        x = tl.gather(grad_x, source, 1)
        y = tl.gather(grad_y, source, 1)
        z = tl.gather(grad_z, source, 1)
        value = tl.where(channel == 0, x, tl.where(channel == 1, y, z))
        if ATOMIC:
            atomic_add_gradient(bank, index * 3 + channel, value, index >= 0)
        else:
            tl.store(bank + index * 3 + channel, value, index >= 0)
