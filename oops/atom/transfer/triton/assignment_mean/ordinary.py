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
from triton.language.extra.cuda import libdevice

from ...assignment import _projected_weight_adjoint, _shared_projection

GRID_PROGRAMS = 32768


@triton.jit
def _batch_pointer(base, flat, prefix: tl.constexpr, strides: tl.constexpr):
    for ordinal in tl.static_range(len(prefix) - 1, -1, -1):
        base += (flat % prefix[ordinal]) * strides[ordinal]
        flat //= prefix[ordinal]
    return base


@triton.jit
def _vjp_signal(
    totals,
    g,
    epsilon,
    output,
    rows,
    tokens,
    channels,
    PREFIX: tl.constexpr,
    G_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lanes = tl.arange(0, BLOCK).to(tl.int64)
    for row in range(tl.program_id(0).to(tl.int64), rows, tl.num_programs(0).to(tl.int64)):
        total = totals + row * (channels + 1)
        grad = _batch_pointer(g, row // tokens, PREFIX, G_STRIDE) + (row % tokens) * G_STRIDE[-2]
        out = output + row * (channels + 1)
        count = tl.load(total + channels)
        positive = count > 0.0
        divisor = tl.where(positive, count + tl.load(epsilon), 1.0)
        work: tl.constexpr = tl.float64 if totals.dtype.element_ty == tl.float64 else tl.float32
        accumulated = tl.full((BLOCK,), 0.0, work)
        for begin in range(0, channels, BLOCK):
            c = begin + lanes
            live = c < channels
            seed = tl.load(grad + c * G_STRIDE[-1], live, 0.0)
            ratio_seed = libdevice.div_rn(seed, divisor)
            tl.store(out + c, ratio_seed, live)
            num = tl.load(total + c, live, 0.0)
            accumulated += tl.where(live, ratio_seed * libdevice.div_rn(num, divisor), 0.0)
        tl.store(out + channels, tl.where(positive, -tl.sum(accumulated, 0), 0.0))


@triton.jit
def _vjp_finish(
    packed,
    x,
    m,
    dx,
    dm,
    rows,
    atoms,
    channels,
    PREFIX: tl.constexpr,
    P_STRIDE: tl.constexpr,
    X_STRIDE: tl.constexpr,
    M_STRIDE: tl.constexpr,
    NEED_X: tl.constexpr,
    NEED_M: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lanes = tl.arange(0, BLOCK).to(tl.int64)
    for row in range(tl.program_id(0).to(tl.int64), rows, tl.num_programs(0).to(tl.int64)):
        a, batch = row % atoms, row // atoms
        source = _batch_pointer(packed, batch, PREFIX, P_STRIDE) + a * P_STRIDE[-2]
        if NEED_X:
            factor = tl.load(_batch_pointer(m, batch, PREFIX, M_STRIDE) + a * M_STRIDE[-1])
        if NEED_M:
            atom = _batch_pointer(x, batch, PREFIX, X_STRIDE) + a * X_STRIDE[-2]
            work: tl.constexpr = tl.float64 if packed.dtype.element_ty == tl.float64 else tl.float32
            total = tl.full((BLOCK,), 0.0, work)
        for begin in range(0, channels, BLOCK):
            c = begin + lanes
            live = c < channels
            q = tl.load(source + c * P_STRIDE[-1], live, 0.0)
            if NEED_X:
                tl.store(dx + row * channels + c, q * factor, live)
            if NEED_M:
                value = tl.load(atom + c * X_STRIDE[-1], live, 0.0)
                total += q * value
        if NEED_M:
            tl.store(dm + row, tl.sum(total, 0) + tl.load(source + channels * P_STRIDE[-1]))


def _ordinary_vjps(
    atom: Tensor,
    weights: Tensor,
    mask: Tensor,
    offset: Tensor,
    upstream: Tensor,
    features: Tensor,
    totals: Tensor,
    need_atom: bool,
    need_weights: bool,
    need_mask: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    atoms, channels = atom.shape[-2:]
    tokens = weights.shape[-1]
    prefix = totals.shape[:-2]
    batches = prod(prefix)
    block = min(512, max(32, triton.next_power_of_2(channels)))
    signal = totals.new_empty(totals.shape)
    _vjp_signal.run(
        totals,
        upstream,
        offset,
        signal,
        batches * tokens,
        tokens,
        channels,
        prefix,
        upstream.stride(),
        block,
        enable_fp_fusion=False,
        num_warps=4,
        grid=(min(batches * tokens, GRID_PROGRAMS),),
        warmup=False,
    )
    weight_gradient = _projected_weight_adjoint(features, signal, weights) if need_weights else None
    if not (need_atom or need_mask):
        return None, weight_gradient, None

    packed = _shared_projection(weights, signal)
    atom_values = atom.resolve_neg().expand(*prefix, atoms, channels) if need_mask else atom
    mask_values = mask.resolve_neg().expand(*prefix, atoms) if need_atom else mask
    atom_gradient = torch.empty((*prefix, atoms, channels), device=atom.device, dtype=atom.dtype) if need_atom else None
    mask_gradient = torch.empty((*prefix, atoms), device=mask.device, dtype=mask.dtype) if need_mask else None
    _vjp_finish.run(
        packed,
        atom_values,
        mask_values,
        packed if atom_gradient is None else atom_gradient,
        packed if mask_gradient is None else mask_gradient,
        batches * atoms,
        atoms,
        channels,
        prefix,
        packed.stride(),
        atom_values.stride(),
        mask_values.stride(),
        need_atom,
        need_mask,
        block,
        enable_fp_fusion=False,
        num_warps=4,
        grid=(min(batches * atoms, GRID_PROGRAMS),),
        warmup=False,
    )
    if atom_gradient is not None:
        atom_gradient = atom_gradient.sum_to_size(atom.shape).contiguous()
    if mask_gradient is not None:
        mask_gradient = mask_gradient.sum_to_size(mask.shape).contiguous()
    return atom_gradient, weight_gradient, mask_gradient
