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
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    compact_shape,
    copy_cuda_operand,
    empty_contiguous,
    needs_grad,
    restore_compact_view,
)

from .generic import (
    PreparedNormProjection,
    _cast_projection_weight,
    _norm_projection_output_shape,
    norm_projection_backward,
    norm_projection_forward,
    require_norm_projection_precision,
)


def triton_norm_projection(
    pair: Tensor,
    norm_weight: Tensor,
    norm_bias: Tensor | None,
    projection_weight: Tensor,
    eps: float,
    input_precision: str,
    guard_input_precision: bool,
    *,
    output_layout: str = "head_last",
    prepared: PreparedNormProjection | None = None,
    prepared_dtype: torch.dtype | None = None,
    packed: bool = False,
    rows_live: int = 1,
    save_prepared_pair: bool = False,
) -> Tensor:
    eps = float(eps)
    if prepared is None:
        save_prepared_weight = (
            prepared_dtype is not None
            and projection_weight.dtype != prepared_dtype
            and needs_grad(pair, norm_weight, norm_bias)
            and not statically_known_true(_live_projection(pair, projection_weight) * rows_live == 0)
        )
        return _norm_projection_forward(
            pair,
            norm_weight,
            norm_bias,
            projection_weight,
            eps,
            output_layout,
            input_precision,
            guard_input_precision,
            prepared_dtype,
            packed,
            rows_live,
            save_prepared_pair,
            save_prepared_weight,
        )[0]
    if needs_grad(pair, norm_weight, norm_bias, projection_weight):
        return _EagerNormProjection.apply(
            pair,
            norm_weight,
            norm_bias,
            projection_weight,
            eps,
            output_layout,
            input_precision,
            prepared,
        )
    return norm_projection_forward(
        pair,
        norm_weight,
        norm_bias,
        projection_weight,
        eps,
        output_layout,
        input_precision,
        prepared.forward,
    )


@torch.library.custom_op(
    "oops::_norm_projection_logical_forward",
    mutates_args=(),
    schema=(
        "(Tensor pair, Tensor norm_weight, Tensor? norm_bias, Tensor projection_weight, "
        "float eps, str output_layout, str input_precision, bool guard_input_precision, "
        "ScalarType? prepared_dtype, bool packed, SymInt rows_live, bool save_prepared_pair, "
        "bool save_prepared_weight) -> (Tensor, Tensor?, Tensor?)"
    ),
)
def _norm_projection_forward(
    pair: Tensor,
    norm_weight: Tensor,
    norm_bias: Tensor | None,
    projection_weight: Tensor,
    eps: float,
    output_layout: str,
    input_precision: str,
    guard_input_precision: bool,
    prepared_dtype: torch.dtype | None,
    packed: bool,
    rows_live: int,
    save_prepared_pair: bool,
    save_prepared_weight: bool,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    if guard_input_precision:
        dtype = projection_weight.dtype if prepared_dtype is None else prepared_dtype
        require_norm_projection_precision(dtype, input_precision)
    prepared_pair = None
    if save_prepared_pair:
        prepared_pair = copy_cuda_operand(pair, pair.dtype) if rows_live else _prepared_pair_metadata(pair, rows_live)
    prepared_weight = None
    forward_weight = projection_weight
    if save_prepared_weight:
        assert prepared_dtype is not None
        live = _live_projection(pair, projection_weight) * rows_live
        if live:
            prepared_weight = _cast_projection_weight(projection_weight, prepared_dtype).contiguous()
            forward_weight = prepared_weight
        else:
            prepared_weight = _prepared_weight_metadata(projection_weight, prepared_dtype, live)
    if not rows_live:
        projected = _logical_projection_output(
            pair, projection_weight, output_layout, prepared_dtype, packed, rows_live
        )
    else:
        projected = norm_projection_forward(
            pair if prepared_pair is None else prepared_pair,
            norm_weight,
            norm_bias,
            forward_weight,
            eps,
            output_layout,
            input_precision,
            prepared_dtype=prepared_dtype,
            packed=packed,
        )
    return projected, prepared_pair, prepared_weight


@torch.library.register_fake(_norm_projection_forward)
def _norm_projection_forward_fake(
    pair: Tensor,
    norm_weight: Tensor,
    norm_bias: Tensor | None,
    projection_weight: Tensor,
    eps: float,
    output_layout: str,
    input_precision: str,
    guard_input_precision: bool,
    prepared_dtype: torch.dtype | None,
    packed: bool,
    rows_live: int,
    save_prepared_pair: bool,
    save_prepared_weight: bool,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    del norm_weight, norm_bias, eps, input_precision, guard_input_precision
    projected = _logical_projection_output(pair, projection_weight, output_layout, prepared_dtype, packed, rows_live)
    prepared_pair = _prepared_pair_metadata(pair, rows_live) if save_prepared_pair else None
    prepared_weight = None
    if save_prepared_weight:
        assert prepared_dtype is not None
        live = _live_projection(pair, projection_weight) * rows_live
        prepared_weight = _prepared_weight_metadata(projection_weight, prepared_dtype, live)
    return projected, prepared_pair, prepared_weight


def _prepared_pair_metadata(pair: Tensor, rows_live: int) -> Tensor:
    return empty_contiguous((pair.shape[0] * rows_live, *pair.shape[1:]), device=pair.device, dtype=pair.dtype)


def _prepared_weight_metadata(weight: Tensor, dtype: torch.dtype, live: int) -> Tensor:
    return empty_contiguous((weight.shape[0] * live, weight.shape[1]), device=weight.device, dtype=dtype)


def _logical_projection_output(
    pair: Tensor, weight: Tensor, layout: str, dtype: torch.dtype | None, packed: bool, rows_live: int
) -> Tensor:
    rows, *tail = _norm_projection_output_shape(pair, weight.shape[0], layout, packed=packed)
    return empty_contiguous((rows * rows_live, *tail), device=weight.device, dtype=dtype or weight.dtype)


_NORM_PROJECTION_BACKWARD_SCHEMA = (
    "(Tensor upstream, Tensor pair, Tensor norm_weight, Tensor? norm_bias, Tensor projection_weight, "
    "float eps, str output_layout, str input_precision, bool need_pair, bool need_norm_weight, "
    "bool need_norm_bias, bool need_projection_weight, ScalarType? prepared_dtype, bool packed, "
    "Tensor? prepared_weight)"
    " -> (Tensor?, Tensor?, Tensor?, Tensor?)"
)


@torch.library.custom_op(
    "oops::_norm_projection_logical_backward", mutates_args=(), schema=_NORM_PROJECTION_BACKWARD_SCHEMA
)
def _norm_projection_backward(
    upstream: Tensor,
    pair: Tensor,
    norm_weight: Tensor,
    norm_bias: Tensor | None,
    projection_weight: Tensor,
    eps: float,
    output_layout: str,
    input_precision: str,
    need_pair: bool,
    need_norm_weight: bool,
    need_norm_bias: bool,
    need_projection_weight: bool,
    prepared_dtype: torch.dtype | None,
    packed: bool,
    prepared_weight: Tensor | None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    return norm_projection_backward(
        upstream,
        pair,
        norm_weight,
        norm_bias,
        projection_weight,
        eps,
        output_layout,
        input_precision,
        (need_pair, need_norm_weight, need_norm_bias, need_projection_weight),
        prepared_dtype=prepared_dtype,
        packed=packed,
        prepared_weight=prepared_weight,
    )


@torch.library.register_fake(_norm_projection_backward)
def _norm_projection_backward_fake(
    upstream: Tensor,
    pair: Tensor,
    norm_weight: Tensor,
    norm_bias: Tensor | None,
    projection_weight: Tensor,
    eps: float,
    output_layout: str,
    input_precision: str,
    need_pair: bool,
    need_norm_weight: bool,
    need_norm_bias: bool,
    need_projection_weight: bool,
    prepared_dtype: torch.dtype | None,
    packed: bool,
    prepared_weight: Tensor | None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    del eps, output_layout, input_precision, packed, prepared_weight
    live = (
        1 if prepared_dtype is None else _live_projection(pair, projection_weight) * torch.sym_min(1, upstream.numel())
    )
    grads = tuple(
        (
            empty_contiguous(compact_shape(value.shape, live), device=value.device, dtype=value.dtype)
            if needed and value is not None
            else None
        )
        for value, needed in zip(
            (pair, norm_weight, norm_bias, projection_weight),
            (need_pair, need_norm_weight, need_norm_bias, need_projection_weight),
            strict=True,
        )
    )
    return grads[0], grads[1], grads[2], grads[3]


def _live_projection(pair: Tensor, projection_weight: Tensor) -> int:
    return torch.sym_min(1, pair.numel()) * torch.sym_min(1, projection_weight.shape[0])


def _save_gradient_context(ctx, pair, norm_weight, norm_bias, projection_weight, prepared_weight=None) -> None:
    ctx.gradient_demand = tuple(ctx.needs_input_grad[:4])
    need_pair, need_norm_weight, _need_norm_bias, need_projection_weight = ctx.gradient_demand
    if not (need_pair or need_norm_weight or need_projection_weight):
        ctx.pair_metadata = pair.shape, pair.dtype
        pair = None
    ctx.affine_metadata = None
    if not (need_pair or need_projection_weight):
        ctx.affine_metadata = tuple(
            None if value is None else (value.shape, value.dtype) for value in (norm_weight, norm_bias)
        )
        norm_weight = norm_bias = None
    ctx.save_for_backward(pair, norm_weight, norm_bias, projection_weight, prepared_weight)


def _saved_gradient_inputs(ctx):
    pair, norm_weight, norm_bias, projection_weight, prepared_weight = ctx.saved_tensors
    if pair is None:
        shape, dtype = ctx.pair_metadata
        pair = torch.empty((), device=projection_weight.device, dtype=dtype).expand(shape)
    if ctx.affine_metadata is not None:
        norm_weight, norm_bias = (
            None if spec is None else torch.empty((), device=projection_weight.device, dtype=spec[1]).expand(spec[0])
            for spec in ctx.affine_metadata
        )
    return pair, norm_weight, norm_bias, projection_weight, prepared_weight


def _norm_projection_forward_setup_context(
    ctx,
    inputs: tuple[
        Tensor, Tensor, Tensor | None, Tensor, float, str, str, bool, torch.dtype | None, bool, int, bool, bool
    ],
    output: tuple[Tensor, Tensor | None, Tensor | None],
) -> None:
    _, prepared_pair, prepared_weight = output
    ctx.mark_non_differentiable(*(value for value in output[1:] if value is not None))
    ctx.set_materialize_grads(False)
    pair, norm_weight, norm_bias, projection_weight, eps, layout, precision, _, prepared_dtype, packed, rows_live = (
        inputs[:11]
    )
    ctx.empty = statically_known_true(_live_projection(pair, projection_weight) * rows_live == 0)
    if ctx.empty:
        ctx.gradient_metadata = tuple(
            (value.shape, value.device, value.dtype) if needed else None
            for value, needed in zip(inputs[:4], ctx.needs_input_grad[:4], strict=True)
        )
        return
    ctx.pair_shape = pair.shape
    _save_gradient_context(
        ctx,
        pair if prepared_pair is None else prepared_pair,
        norm_weight,
        norm_bias,
        projection_weight,
        prepared_weight,
    )
    ctx.eps = eps
    ctx.output_layout = layout
    ctx.input_precision = precision
    ctx.prepared_dtype = prepared_dtype
    ctx.packed = packed
    ctx.rows_live = rows_live


def _norm_projection_forward_autograd_backward(
    ctx,
    upstream: Tensor | None,
    _grad_prepared_pair: Tensor | None,
    _grad_prepared_weight: Tensor | None,
) -> tuple[Tensor | None, ...]:
    if upstream is None:
        return (None,) * len(ctx.needs_input_grad)
    if ctx.empty:
        grads = tuple(
            None if spec is None else torch.zeros((), device=spec[1], dtype=spec[2]).expand(spec[0])
            for spec in ctx.gradient_metadata
        )
        return (*grads, *((None,) * 9))
    pair, norm_weight, norm_bias, projection_weight, prepared_weight = _saved_gradient_inputs(ctx)
    grads = _norm_projection_backward(
        upstream,
        pair,
        norm_weight,
        norm_bias,
        projection_weight,
        ctx.eps,
        ctx.output_layout,
        ctx.input_precision,
        *ctx.gradient_demand,
        ctx.prepared_dtype,
        ctx.packed,
        prepared_weight,
    )
    if ctx.prepared_dtype is not None:
        live = _live_projection(pair, projection_weight) * ctx.rows_live
        shapes = (
            ctx.pair_shape,
            norm_weight.shape,
            None if norm_bias is None else norm_bias.shape,
            projection_weight.shape,
        )
        grads = tuple(
            None if grad is None or shape is None else restore_compact_view(grad, shape, live)
            for grad, shape in zip(grads, shapes, strict=True)
        )
    grad_pair, grad_norm_weight, grad_norm_bias, grad_projection_weight = grads
    return (
        grad_pair,
        grad_norm_weight,
        grad_norm_bias if norm_bias is not None else None,
        grad_projection_weight,
        *((None,) * 9),
    )


torch.library.register_autograd(
    _norm_projection_forward,
    _norm_projection_forward_autograd_backward,
    setup_context=_norm_projection_forward_setup_context,
)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in ("_norm_projection_logical_forward", "_norm_projection_logical_backward"):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)


class _EagerNormProjection(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx,
        pair: Tensor,
        norm_weight: Tensor,
        norm_bias: Tensor | None,
        projection_weight: Tensor,
        eps: float,
        output_layout: str,
        input_precision: str,
        prepared: PreparedNormProjection,
    ) -> Tensor:
        output = norm_projection_forward(
            pair,
            norm_weight,
            norm_bias,
            projection_weight,
            eps,
            output_layout,
            input_precision,
            prepared.forward,
        )
        _save_gradient_context(ctx, pair, norm_weight, norm_bias, projection_weight)
        ctx.eps = eps
        ctx.output_layout = output_layout
        ctx.input_precision = input_precision
        ctx.prepared = prepared
        return output

    @staticmethod
    def backward(
        ctx,
        upstream: Tensor,
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, None, None, None, None]:
        pair, norm_weight, norm_bias, projection_weight, _ = _saved_gradient_inputs(ctx)
        grad_pair, grad_norm_weight, grad_norm_bias, grad_projection_weight = norm_projection_backward(
            upstream,
            pair,
            norm_weight,
            norm_bias,
            projection_weight,
            ctx.eps,
            ctx.output_layout,
            ctx.input_precision,
            ctx.gradient_demand,
            ctx.prepared,
        )
        return (
            grad_pair,
            grad_norm_weight,
            grad_norm_bias if norm_bias is not None else None,
            grad_projection_weight,
            None,
            None,
            None,
            None,
        )
