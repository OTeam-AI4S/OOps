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
from torch import Tensor

from oops.runtime import empty_contiguous, resolve_neg_preserving_broadcast

from .layout import (
    STATS_WIDTH,
    _broadcast_operands,
    _dense_stats_shape,
    _is_signed_integer_weight,
    _output_dtype,
    _work_dtype,
)


def _forward(
    values: Tensor, weights: Tensor, *, save_stats: bool, packed: bool = False
) -> tuple[Tensor, Tensor | None]:
    assert not values.is_cuda and not weights.is_cuda
    work = _work_dtype(values, weights)
    if not packed and not values.numel():
        shape = values.shape[:-1]
        rows = prod(shape)
        dtype = _output_dtype(values, weights)
        output = (
            torch.full(shape, float("nan"), dtype=dtype, device=values.device)
            if rows
            else empty_contiguous(shape, dtype=dtype, device=values.device)
        )
        stats = (
            empty_contiguous(
                _dense_stats_shape(values.shape, rows=rows),
                dtype=work,
                device=values.device,
            )
            if save_stats
            else None
        )
        return output, stats
    if values.numel():
        values = resolve_neg_preserving_broadcast(values)
        weights = resolve_neg_preserving_broadcast(weights)
    x, w = values.to(work), weights.to(work)
    x = torch.where((w == 0) & ~torch.isfinite(x), 0.0, x)
    d = (
        weights.sum(-1, keepdim=True, dtype=torch.int64).to(work)
        if _is_signed_integer_weight(weights)
        else w.sum(-1, keepdim=True)
    )
    mean = (x * w).sum(-1, keepdim=True) / torch.where(d != 0, d, 1.0)
    stats = torch.cat((mean, d), -1) if save_stats else None
    output = torch.where(d != 0, mean, float("nan")).squeeze(-1).to(_output_dtype(values, weights))
    return output, stats


def _backward(
    values: Tensor,
    weights: Tensor,
    stats: Tensor,
    upstream: Tensor,
    need_values: bool,
    need_weights: bool,
    *,
    packed: bool = False,
) -> tuple[Tensor | None, Tensor | None]:
    assert not values.is_cuda and not weights.is_cuda

    def reduce_gradient(gradient: Tensor, operand: Tensor) -> Tensor:
        reduced = gradient.sum_to_size(operand.shape)
        if packed:
            # Shared inputs must accumulate over the batch before the final cast.
            return reduced
        return reduced.to(operand.dtype, memory_format=torch.contiguous_format, copy=not reduced.is_contiguous())

    x, w = _broadcast_operands(values, weights)
    if x.numel():
        if need_weights:
            x = resolve_neg_preserving_broadcast(x)
        w = resolve_neg_preserving_broadcast(w)
    if stats.numel():
        stats = resolve_neg_preserving_broadcast(stats)
    if upstream.numel():
        upstream = resolve_neg_preserving_broadcast(upstream)
    gx = gw = None
    w, g = w.to(stats.dtype), upstream.to(stats.dtype).unsqueeze(-1)
    mean, d = stats.split(1, -1)
    present = d != 0
    denominator = torch.where(present, d, 1.0)
    if need_values:
        gx = g * (w / denominator)
        gx = reduce_gradient(torch.where(present & (w != 0), gx, 0.0), values)
    if need_weights:
        x = x.to(stats.dtype)
        x = torch.where((w == 0) & ~torch.isfinite(x), 0.0, x)
        gw = g * ((x - mean) / denominator)
        gw = reduce_gradient(torch.where(present, gw, 0.0), weights)
    return gx, gw


def _pack(samples: list[Tensor], order: tuple[int, ...], ragged_rank: int) -> Tensor:
    if not ragged_rank:
        return torch.stack([sample.permute(order) for sample in samples])
    return torch.cat([sample.permute(order).flatten(0, ragged_rank - 1) for sample in samples])


def _packed_forward(
    values: Tensor,
    weights: Tensor,
    samples: list[tuple[Tensor, Tensor]],
    order: tuple[int, ...],
    ragged_rank: int,
    prefix: list[int],
    save_stats: bool,
) -> tuple[Tensor, Tensor | None]:
    assert not values.is_cuda and not weights.is_cuda
    outputs = []
    states = []
    for x, w in samples:
        output, state = _forward(x, w, save_stats=save_stats, packed=True)
        outputs.append(output)
        if state is not None:
            states.append(state)
    output = (
        _pack(outputs, order, ragged_rank)
        if outputs
        else torch.empty((0, *prefix), dtype=_output_dtype(values, weights), device=values.device)
    )
    stats = None
    if states:
        stats = _pack(states, (*order, len(order)), ragged_rank)
    elif save_stats:
        stats = torch.empty((0, *prefix, STATS_WIDTH), dtype=_work_dtype(values, weights), device=values.device)
    return output, stats


def _collect(
    grads: list[Tensor], operand: Tensor, offsets: Tensor | None, order: list[int], rank: int, needed: bool
) -> Tensor | None:
    if not grads:
        return torch.zeros(operand.shape, dtype=operand.dtype, device=operand.device) if needed else None
    if offsets is not None:
        result = _pack(grads, tuple(order), len(order) + 1 - operand.ndim)
    elif operand.ndim == rank + 1:
        result = torch.stack(grads).sum_to_size(operand.shape)
    else:
        result = torch.stack(grads).sum(0)
    return result.to(operand.dtype).contiguous()


def _packed_backward(
    values: Tensor,
    weights: Tensor,
    xs: tuple[Tensor, ...],
    ws: tuple[Tensor, ...],
    states: tuple[Tensor, ...],
    upstreams: tuple[Tensor, ...],
    value_offsets: Tensor | None,
    weight_offsets: Tensor | None,
    value_order: list[int],
    weight_order: list[int],
    rank: int,
    need_values: bool,
    need_weights: bool,
) -> tuple[Tensor | None, Tensor | None]:
    assert not values.is_cuda and not weights.is_cuda
    value_grads, weight_grads = [], []
    for x, w, state, sample_upstream in zip(xs, ws, states, upstreams, strict=True):
        gx, gw = _backward(x, w, state, sample_upstream, need_values, need_weights, packed=True)
        if gx is not None:
            value_grads.append(gx)
        if gw is not None:
            weight_grads.append(gw)
    return (
        _collect(value_grads, values, value_offsets, value_order, rank, need_values),
        _collect(weight_grads, weights, weight_offsets, weight_order, rank, need_weights),
    )
