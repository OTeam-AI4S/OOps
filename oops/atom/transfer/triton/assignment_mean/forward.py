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

from oops.runtime import broadcast_shapes, cuda_device_context

from ...assignment import _shared_projection
from .ordinary import GRID_PROGRAMS, _batch_pointer


@triton.jit
def _pack_features(
    atom, mask, features, cells, atoms, channels, prefix: tl.constexpr, a: tl.constexpr, m: tl.constexpr
):
    for block in range(tl.program_id(0).to(tl.int64), tl.cdiv(tl.cast(cells, tl.int64), 256), tl.num_programs(0)):
        lane = block * 256 + tl.arange(0, 256)
        row, channel = lane // (channels + 1), lane % (channels + 1)
        batch, index = row // atoms, row % atoms
        live = lane < cells
        source = _batch_pointer(atom, batch, prefix, a) + index * a[-2] + channel * a[-1]
        coefficient = _batch_pointer(mask, batch, prefix, m) + index * m[-1]
        value = tl.load(source, live & (channel < channels), 1.0)
        weight = tl.load(coefficient, live, 0.0)
        tl.store(features + lane, value * weight, live)


@triton.jit
def _finish_mean(totals, offset, output, cells, channels):
    epsilon = tl.load(offset)
    for block in range(tl.program_id(0).to(tl.int64), tl.cdiv(tl.cast(cells, tl.int64), 256), tl.num_programs(0)):
        lane = block * 256 + tl.arange(0, 256)
        row, channel = lane // channels, lane % channels
        live = lane < cells
        base = totals + row * (channels + 1)
        count = tl.load(base + channels, live, 0.0)
        numerator = tl.load(base + channel, live, 0.0)
        tl.store(output + lane, libdevice.div_rn(numerator, tl.where(count > 0, count + epsilon, 1.0)), live)


def assignment_mean_metadata(
    atom: Tensor, weights: Tensor, mask: Tensor, *, symbolic: bool = False
) -> tuple[Tensor, Tensor, Tensor]:
    prefix = broadcast_shapes(atom.shape[:-2], weights.shape[:-2], mask.shape[:-1], symbolic=symbolic)
    feature_prefix = prefix if atom.is_cuda else broadcast_shapes(atom.shape[:-2], mask.shape[:-1], symbolic=symbolic)
    atoms, channels = atom.shape[-2:]
    tokens = weights.shape[-1]
    live = (
        torch.sym_min(atoms, 1) * torch.sym_min(channels, 1) * torch.sym_min(tokens, 1) * torch.sym_min(prod(prefix), 1)
    )
    return (
        torch.empty((*prefix, tokens, channels), device=atom.device, dtype=atom.dtype),
        torch.empty((*feature_prefix, live * atoms, channels + 1), device=atom.device, dtype=atom.dtype),
        torch.empty((*prefix, live * tokens, channels + 1), device=atom.device, dtype=atom.dtype),
    )


def assignment_mean_forward(
    atom: Tensor, weights: Tensor, mask: Tensor, offset: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    prefix = torch.broadcast_shapes(atom.shape[:-2], weights.shape[:-2], mask.shape[:-1])
    atoms, channels = atom.shape[-2:]
    tokens = weights.shape[-1]
    batches = prod(prefix)
    if not (batches and atoms and tokens and channels):
        output, features, totals = assignment_mean_metadata(atom, weights, mask)
        return output.zero_(), features, totals

    with cuda_device_context(atom.device):
        x = atom.resolve_neg().expand(*prefix, atoms, channels)
        m = mask.resolve_neg().expand(*prefix, atoms)
        features = torch.empty((*prefix, atoms, channels + 1), device=atom.device, dtype=atom.dtype)
        _pack_features[(min(triton.cdiv(features.numel(), 256), GRID_PROGRAMS),)](
            x, m, features, features.numel(), atoms, channels, prefix, x.stride(), m.stride()
        )
        totals = _shared_projection(weights.resolve_neg().transpose(-1, -2), features).contiguous()
        output = torch.empty((*prefix, tokens, channels), device=atom.device, dtype=atom.dtype)
        _finish_mean[(min(triton.cdiv(output.numel(), 256), GRID_PROGRAMS),)](
            totals, offset, output, output.numel(), channels
        )
    return output, features, totals
