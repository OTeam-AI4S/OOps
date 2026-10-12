# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from itertools import accumulate
from math import prod

import torch
from danling.tensors import NestedTensor
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import compact_shape, needs_grad, require_strided, unsupported
from oops.runtime.nested import require_matching_axes

from . import native
from .dense import _weighted_mean_dense
from .layout import (
    STATS_WIDTH,
    _aligned_ragged,
    _broadcast_operands,
    _check_ragged_lengths,
    _output_dtype,
    _output_layout,
    _output_order,
    _packed_weight_gradient_live,
    _restore_adjoint,
    _samples,
    _uniform_observation_weights,
    _unpack,
    _work_dtype,
    _wrap_output,
)
from .triton.generic import _grouped_adjoint, _grouped_forward


def _weighted_mean_nested(values: Tensor | NestedTensor, weights: Tensor | NestedTensor) -> Tensor | NestedTensor:
    nested = tuple(operand for operand in (values, weights) if isinstance(operand, NestedTensor))
    template = nested[0]
    for operand in nested[1:]:
        if len(operand.ragged_dims) > len(template.ragged_dims):
            template = operand
    rank = max(len(operand.packed_dim_order) for operand in nested)
    for operand in (values, weights):
        if not isinstance(operand, NestedTensor):
            element_rank = operand.ndim if operand.ndim <= 1 else operand.ndim - 1
            rank = max(rank, element_rank)
    if rank < 1:
        raise ValueError("weighted_mean requires a final observation axis")
    vx = values.values() if isinstance(values, NestedTensor) else values
    wx = weights.values() if isinstance(weights, NestedTensor) else weights
    require_strided("weighted_mean", vx, wx)
    # Packing a common ragged prefix leaves the observation axis and all
    # broadcast dimensions intact. Each packed row reduces independently.
    levels = len(template.ragged_dims)
    if 0 < levels < rank and all(
        (
            operand.packed_dim_order == tuple(range(rank)) and len(operand.ragged_dims) == levels
            if isinstance(operand, NestedTensor)
            else operand.ndim <= rank - levels
        )
        for operand in (values, weights)
    ):
        if isinstance(values, NestedTensor) and isinstance(weights, NestedTensor):
            require_matching_axes(
                values.element_sizes()[:, :levels],
                weights.element_sizes()[:, :levels],
                "weighted_mean nested sample lengths disagree",
            )
        return template.packed_with_static_tail(_weighted_mean_dense(vx, wx))
    if not template.batch_first:
        if not isinstance(values, NestedTensor) and values.ndim == rank + 1:
            vx = vx.transpose(0, 1)
        if not isinstance(weights, NestedTensor) and weights.ndim == rank + 1:
            wx = wx.transpose(0, 1)
    vo = values.packed_offsets() if isinstance(values, NestedTensor) else None
    wo = weights.packed_offsets() if isinstance(weights, NestedTensor) else None
    vs = values.element_sizes() if isinstance(values, NestedTensor) else None
    ws = weights.element_sizes() if isinstance(weights, NestedTensor) else None
    vp = list(values.packed_dim_order) if isinstance(values, NestedTensor) else []
    wp = list(weights.packed_dim_order) if isinstance(weights, NestedTensor) else []
    offsets = vo if vo is not None else wo
    assert offsets is not None
    ragged, prefix, shape, rows = _output_layout(values, weights, vx, wx, rank, offsets.numel() - 1)
    coefficients = None if _uniform_observation_weights(wx, wo, wp) else wx
    save_stats = needs_grad(vx, coefficients) and not statically_known_true((vx.numel() == 0) | (wx.numel() == 0))
    output, _, sizes = _packed_forward(
        vx, wx, vo, wo, vs, ws, vp, wp, list(ragged), list(prefix), rank, rows, save_stats
    )
    return _wrap_output(output, sizes, ragged, shape, template.batch_first)


@torch.library.custom_op("oops::_weighted_mean_packed_forward", mutates_args=())
def _packed_forward(
    values: Tensor,
    weights: Tensor,
    value_offsets: Tensor | None,
    weight_offsets: Tensor | None,
    value_sizes: Tensor | None,
    weight_sizes: Tensor | None,
    value_order: list[int],
    weight_order: list[int],
    output_ragged: list[int],
    prefix: list[int],
    rank: int,
    rows: int | None,
    save_stats: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    del rows
    offsets = value_offsets if value_offsets is not None else weight_offsets
    assert offsets is not None
    batch = offsets.numel() - 1
    xs = _samples(values, value_offsets, value_sizes, value_order, rank, batch)
    ws = _samples(weights, weight_offsets, weight_sizes, weight_order, rank, batch)
    x_ragged = _aligned_ragged(values, value_order, rank)
    w_ragged = _aligned_ragged(weights, weight_order, rank)
    order = _output_order(output_ragged, rank)
    pairs = []
    for x, w in zip(xs, ws, strict=True):
        _check_ragged_lengths(x, w, x_ragged, w_ragged, rank)
        pairs.append(_broadcast_operands(x, w))
    sizes = torch.tensor([x.shape[:-1] for x, _ in pairs], dtype=torch.int64, device="cpu").reshape(batch, rank - 1)
    forward = _grouped_forward if values.is_cuda else native._packed_forward
    output, stats = forward(values, weights, pairs, order, len(output_ragged), prefix, save_stats)
    if stats is None:
        stats = torch.empty(0, dtype=_work_dtype(values, weights), device=values.device)
    return output, stats, sizes


@_packed_forward.register_fake
def _packed_forward_fake(
    values: Tensor,
    weights: Tensor,
    value_offsets: Tensor | None,
    weight_offsets: Tensor | None,
    value_sizes: Tensor | None,
    weight_sizes: Tensor | None,
    value_order: list[int],
    weight_order: list[int],
    output_ragged: list[int],
    prefix: list[int],
    rank: int,
    rows: int | None,
    save_stats: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    del value_sizes, weight_sizes, value_order, weight_order
    offsets = value_offsets if value_offsets is not None else weight_offsets
    assert offsets is not None
    batch = offsets.numel() - 1
    resolved_rows: int | torch.SymInt = (
        (torch.library.get_ctx().new_dynamic_size(min=0) if output_ragged else batch) if rows is None else rows
    )
    work = _work_dtype(values, weights)
    state_shape = (resolved_rows, *prefix, STATS_WIDTH) if save_stats else (0,)
    return (
        torch.empty((resolved_rows, *prefix), dtype=_output_dtype(values, weights), device=values.device),
        torch.empty(state_shape, dtype=work, device=values.device),
        torch.empty((batch, rank - 1), dtype=torch.int64, device=offsets.device),
    )


@torch.library.custom_op(
    "oops::_weighted_mean_packed_compact_backward",
    mutates_args=(),
    schema="(Tensor values, Tensor weights, Tensor stats, Tensor upstream, Tensor? value_offsets, "
    "Tensor? weight_offsets, Tensor? value_sizes, Tensor? weight_sizes, int[] value_order, int[] weight_order, "
    "Tensor output_sizes, int[] output_ragged, SymInt rank, bool need_values, bool need_weights) -> (Tensor?, Tensor?)",
)
def _packed_backward(
    values: Tensor,
    weights: Tensor,
    stats: Tensor,
    upstream: Tensor,
    value_offsets: Tensor | None,
    weight_offsets: Tensor | None,
    value_sizes: Tensor | None,
    weight_sizes: Tensor | None,
    value_order: list[int],
    weight_order: list[int],
    output_sizes: Tensor,
    output_ragged: list[int],
    rank: int,
    need_values: bool,
    need_weights: bool,
) -> tuple[Tensor | None, Tensor | None]:
    if not _adjoint_live(values, weights, stats):
        return (
            torch.zeros((1,) * values.ndim, device=values.device, dtype=values.dtype) if need_values else None,
            torch.zeros((1,) * weights.ndim, device=weights.device, dtype=weights.dtype) if need_weights else None,
        )
    offsets = value_offsets if value_offsets is not None else weight_offsets
    assert offsets is not None
    batch = offsets.numel() - 1
    uniform_weights = _uniform_observation_weights(weights, weight_offsets, weight_order)
    need_weight_terms = need_weights and not uniform_weights
    if values.is_cuda:
        stats = stats.contiguous().resolve_neg()
    xs = _samples(values, value_offsets, value_sizes, value_order, rank, batch)
    ws = _samples(weights, weight_offsets, weight_sizes, weight_order, rank, batch)
    sizes = output_sizes.tolist()
    order = _output_order(output_ragged, rank)
    boundaries = list(accumulate((prod(shape[d] for d in output_ragged) for shape in sizes), initial=0))
    states = _unpack(stats, boundaries, sizes, (*order, rank - 1), len(output_ragged))
    upstreams = _unpack(upstream, boundaries, sizes, order, len(output_ragged))
    if values.is_cuda:
        args = values, weights, stats, upstream, xs, ws, states, upstreams
        gx = _grouped_adjoint(*args, value_order, value_offsets, rank, for_values=True) if need_values else None
        gw = (
            _grouped_adjoint(*args, weight_order, weight_offsets, rank, for_values=False) if need_weight_terms else None
        )
    else:
        gx, gw = native._packed_backward(
            values,
            weights,
            xs,
            ws,
            states,
            upstreams,
            value_offsets,
            weight_offsets,
            value_order,
            weight_order,
            rank,
            need_values,
            need_weight_terms,
        )
    if need_weights and uniform_weights:
        gw = torch.zeros((1,) * weights.ndim, device=weights.device, dtype=weights.dtype)
    return gx, gw


def _adjoint_live(values: Tensor, weights: Tensor, stats: Tensor) -> int:
    return torch.sym_min(torch.sym_min(values.numel(), weights.numel()), torch.sym_min(stats.numel(), 1))


@_packed_backward.register_fake
def _packed_backward_fake(
    values: Tensor,
    weights: Tensor,
    stats: Tensor,
    upstream: Tensor,
    value_offsets: Tensor | None,
    weight_offsets: Tensor | None,
    value_sizes: Tensor | None,
    weight_sizes: Tensor | None,
    value_order: list[int],
    weight_order: list[int],
    output_sizes: Tensor,
    output_ragged: list[int],
    rank: int,
    need_values: bool,
    need_weights: bool,
) -> tuple[Tensor | None, Tensor | None]:
    del (
        upstream,
        value_offsets,
        value_sizes,
        weight_sizes,
        value_order,
        output_sizes,
        output_ragged,
        rank,
    )
    live = _adjoint_live(values, weights, stats)
    weight_live = _packed_weight_gradient_live(weights, weight_offsets, weight_order, live)
    return (
        (
            torch.empty(compact_shape(values.shape, live), device=values.device, dtype=values.dtype)
            if need_values
            else None
        ),
        (
            torch.empty(compact_shape(weights.shape, weight_live), device=weights.device, dtype=weights.dtype)
            if need_weights
            else None
        ),
    )


def _setup_context(ctx, inputs, output) -> None:
    values, weights, vo, wo, vs, ws, vp, wp, ragged, _, rank, _, save_stats = inputs
    _, stats, sizes = output
    ctx.mark_non_differentiable(stats, sizes)
    ctx.set_materialize_grads(False)
    ctx.zero_grad_specs = None
    if not save_stats:
        ctx.zero_grad_specs = (values.shape, values.dtype), (weights.shape, weights.dtype)
    else:
        save_values = ctx.needs_input_grad[1] and not _uniform_observation_weights(weights, wo, wp)
        ctx.value_spec = values.shape, values.dtype
        ctx.save_for_backward(values if save_values else None, weights, stats, vo, wo, vs, ws, sizes)
        ctx.value_order, ctx.weight_order, ctx.rank = vp, wp, rank
        ctx.output_ragged = ragged


def _autograd_backward(ctx, upstream: Tensor, grad_stats: Tensor | None, grad_sizes: Tensor | None):
    del grad_stats, grad_sizes
    if torch.is_grad_enabled():
        raise unsupported("weighted_mean", "does not support higher-order AD")
    needs = ctx.needs_input_grad[:2]
    if ctx.zero_grad_specs is not None:
        gx, gw = (
            torch.zeros((), device=upstream.device, dtype=dtype).expand(shape) if needed else None
            for (shape, dtype), needed in zip(ctx.zero_grad_specs, needs, strict=True)
        )
    else:
        values, weights, stats, vo, wo, vs, ws, sizes = ctx.saved_tensors
        if values is None:
            shape, dtype = ctx.value_spec
            values = torch.empty((), device=upstream.device, dtype=dtype).expand(shape)
        gradients = _packed_backward(
            values,
            weights,
            stats,
            upstream,
            vo,
            wo,
            vs,
            ws,
            ctx.value_order,
            ctx.weight_order,
            sizes,
            ctx.output_ragged,
            ctx.rank,
            *needs,
        )
        live = _adjoint_live(values, weights, stats)
        weight_live = _packed_weight_gradient_live(weights, wo, ctx.weight_order, live)
        gx = _restore_adjoint(gradients[0], values.shape, live)
        gw = _restore_adjoint(gradients[1], weights.shape, weight_live)
    return gx, gw, None, None, None, None, None, None, None, None, None, None, None


torch.library.register_autograd(_packed_forward, _autograd_backward, setup_context=_setup_context)

_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in ("_weighted_mean_packed_forward", "_weighted_mean_packed_compact_backward"):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)
