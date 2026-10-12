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

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import has_free_unbacked_symbols, statically_known_true

from oops.runtime import (
    broadcast_shapes,
    compact_shape,
    empty_contiguous,
    functorch_transforms_active,
    is_compiling,
    needs_grad,
    plain_tensor_call,
    unsupported,
)

from . import native
from .layout import (
    _broadcast_operands,
    _dense_stats_shape,
    _output_dtype,
    _restore_adjoint,
    _weight_gradient_live,
    _work_dtype,
)
from .triton import generic


def _execute_forward(values: Tensor, weights: Tensor, save_stats: bool) -> tuple[Tensor, Tensor]:
    values, weights = _broadcast_operands(values, weights)
    if values.is_cuda:
        output, stats = generic._forward(values, weights, tuple(values.shape[:-1]), values.shape[-1], save_stats)
    else:
        output, stats = native._forward(values, weights, save_stats=save_stats)
    if stats is None:
        stats = torch.empty(0, device=values.device, dtype=_work_dtype(values, weights))
    return output, stats


@torch.library.custom_op("oops::_weighted_mean_dense_forward", mutates_args=())
def _forward(values: Tensor, weights: Tensor, save_stats: bool) -> tuple[Tensor, Tensor]:
    return _execute_forward(values, weights, save_stats)


@_forward.register_fake
def _forward_fake(values: Tensor, weights: Tensor, save_stats: bool) -> tuple[Tensor, Tensor]:
    symbolic = has_free_unbacked_symbols(values) or has_free_unbacked_symbols(weights)
    shape = broadcast_shapes(values.shape, weights.shape, symbolic=symbolic)
    work = _work_dtype(values, weights)
    state_shape = _dense_stats_shape(shape) if save_stats else (0,)
    return (
        empty_contiguous(shape[:-1], device=values.device, dtype=_output_dtype(values, weights)),
        empty_contiguous(state_shape, device=values.device, dtype=work),
    )


def _run_backward(
    values: Tensor,
    weights: Tensor,
    stats: Tensor | None,
    upstream: Tensor,
    need_values: bool,
    need_weights: bool,
    live: int,
) -> tuple[Tensor | None, Tensor | None]:
    if not live:
        return (
            torch.zeros((1,) * values.ndim, device=values.device, dtype=values.dtype) if need_values else None,
            torch.zeros((1,) * weights.ndim, device=weights.device, dtype=weights.dtype) if need_weights else None,
        )
    uniform_weights = _weight_gradient_live(weights, 1) == 0
    need_weight_terms = need_weights and not uniform_weights
    assert stats is not None
    backward = generic._backward if values.is_cuda else native._backward
    gx, gw = backward(values, weights, stats, upstream, need_values, need_weight_terms)
    if need_weights and uniform_weights:
        gw = torch.zeros((1,) * weights.ndim, device=weights.device, dtype=weights.dtype)
    return gx, gw


@torch.library.custom_op(
    "oops::_weighted_mean_dense_compact_backward",
    mutates_args=(),
    schema="(Tensor values, Tensor weights, Tensor? stats, Tensor upstream, "
    "bool need_values, bool need_weights, SymInt live) -> (Tensor?, Tensor?)",
)
def _backward(
    values: Tensor,
    weights: Tensor,
    stats: Tensor | None,
    upstream: Tensor,
    need_values: bool,
    need_weights: bool,
    live: int,
) -> tuple[Tensor | None, Tensor | None]:
    return _run_backward(values, weights, stats, upstream, need_values, need_weights, live)


@_backward.register_fake
def _backward_fake(
    values: Tensor,
    weights: Tensor,
    stats: Tensor | None,
    upstream: Tensor,
    need_values: bool,
    need_weights: bool,
    live: int,
) -> tuple[Tensor | None, Tensor | None]:
    del stats, upstream

    def gradient(value, active):
        return value.new_empty(compact_shape(value.shape, active))

    return (
        gradient(values, live) if need_values else None,
        gradient(weights, _weight_gradient_live(weights, live)) if need_weights else None,
    )


def _setup_context(ctx, inputs: tuple[Tensor, Tensor, bool], output: tuple[Tensor, Tensor]) -> None:
    values, weights, _ = inputs
    _, stats = output
    ctx.mark_non_differentiable(stats)
    ctx.set_materialize_grads(False)
    ctx.plain = False
    need_values, need_weights = ctx.needs_input_grad[:2]
    if not (need_values or need_weights):
        return
    save_values = need_weights and weights.ndim != 0 and not statically_known_true(weights.shape[-1] == 1)
    ctx.live = torch.sym_min(stats.numel(), 1)
    ctx.shapes = values.shape, weights.shape
    if statically_known_true(ctx.live == 0):
        ctx.dtypes = values.dtype, weights.dtype
    else:
        ctx.value_dtype = values.dtype
        ctx.save_for_backward(values if save_values else None, weights, stats)


def _autograd_backward(
    ctx, upstream: Tensor | None, grad_stats: Tensor | None
) -> tuple[Tensor | None, Tensor | None, None]:
    del grad_stats
    if upstream is None:
        return None, None, None
    if torch.is_grad_enabled():
        raise unsupported("weighted_mean", "does not support higher-order AD")
    needs = ctx.needs_input_grad[:2]
    if statically_known_true(ctx.live == 0):
        gradients = tuple(
            torch.zeros((), device=upstream.device, dtype=dtype).expand(shape) if need else None
            for dtype, shape, need in zip(ctx.dtypes, ctx.shapes, needs, strict=True)
        )
    else:
        backward = _run_backward if ctx.plain else _backward
        values, weights, stats = ctx.saved_tensors
        if values is None:
            values = torch.empty((), device=upstream.device, dtype=ctx.value_dtype).expand(ctx.shapes[0])
        gradients = backward(values, weights, stats, upstream, needs[0], needs[1], ctx.live)
        gradients = (
            _restore_adjoint(gradients[0], ctx.shapes[0], ctx.live),
            _restore_adjoint(gradients[1], ctx.shapes[1], _weight_gradient_live(weights, ctx.live)),
        )
    return gradients[0], gradients[1], None


torch.library.register_autograd(_forward, _autograd_backward, setup_context=_setup_context)

_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in ("_weighted_mean_dense_forward", "_weighted_mean_dense_compact_backward"):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)


class _WeightedMean(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, weights, save_stats):
        output = _execute_forward(values, weights, save_stats)
        _setup_context(ctx, (values, weights, save_stats), output)
        ctx.plain = True
        return output

    backward = staticmethod(_autograd_backward)


def _weighted_mean_dense(values: Tensor, weights: Tensor) -> Tensor:
    operands = (values, weights)
    transforms_active = not is_compiling() and functorch_transforms_active()
    uniform_weights = weights.ndim == 0 or statically_known_true(weights.shape[-1] == 1)
    save_stats = needs_grad(values) or (not uniform_weights and needs_grad(weights)) or transforms_active
    if plain_tensor_call(*operands):
        return _WeightedMean.apply(values, weights, save_stats)[0]
    return _forward(values, weights, save_stats)[0]
