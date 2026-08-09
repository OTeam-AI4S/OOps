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

from oops.pair.norm_projection.triton import (
    norm_projection_backward,
    norm_projection_forward,
    require_norm_projection_precision,
)
from oops.runtime import (
    compact_shape,
    copy_cuda_operand,
    empty_contiguous,
    restore_compact_view,
)

from .precision import _require_pair_weighted_average_native_matmul_state
from .triton.dense_generic import _run_dense_backward, _run_dense_forward
from .triton.projection import _prepare_projections, _restore_projections

_PARAMETERS = (
    "SymInt num_heads, float msa_norm_eps, float pair_norm_eps, str pair_precision, "
    "str msa_precision, int native_matmul_state"
)


@torch.library.custom_op(
    "oops::_pair_weighted_average_dense_projected_forward",
    mutates_args=(),
    device_types="cuda",
    schema=(
        f"(Tensor[] operands, Tensor? pair_mask, {_PARAMETERS}, ScalarType dtype, bool save_prepared_pair, "
        "bool pack_logits_weight, bool transpose_pair, float mask_value, bool additive_mask, "
        "bool mask_in_projection_dtype) "
        "-> (Tensor, Tensor, Tensor, Tensor?)"
    ),
)
def _pair_weighted_average_dense_projected_forward(
    operands,
    pair_mask,
    num_heads,
    msa_norm_eps,
    pair_norm_eps,
    pair_precision,
    msa_precision,
    native_matmul_state,
    dtype,
    save_prepared_pair,
    pack_logits_weight,
    transpose_pair,
    mask_value,
    additive_mask,
    mask_in_projection_dtype,
):
    msa, pair, msa_norm_weight, msa_norm_bias, pair_norm_weight, pair_norm_bias, *weights = operands
    _require_pair_weighted_average_native_matmul_state(native_matmul_state)
    require_norm_projection_precision(dtype, pair_precision)
    if not msa.numel() or not weights[0].shape[0]:
        pair_logits = empty_contiguous((0, *pair.shape[1:-1], num_heads), device=pair.device, dtype=dtype)
        if transpose_pair:
            pair_logits = pair_logits.transpose(-3, -2)
        prepared_pair = (
            torch.empty((1,) * pair.ndim, device=pair.device, dtype=pair.dtype) if save_prepared_pair else None
        )
        result = empty_contiguous(msa.shape, device=msa.device, dtype=dtype).zero_()
        return result, pair_logits, pair_logits.new_empty(0), prepared_pair
    copies_needed = _projection_copies(weights, dtype, pack_logits_weight)
    (value, gate, projection, output), bank = _prepare_projections(weights, dtype, copies_needed)
    prepared_pair = copy_cuda_operand(pair, pair.dtype) if save_prepared_pair else None
    pair_logits = norm_projection_forward(
        pair if prepared_pair is None else prepared_pair,
        pair_norm_weight,
        pair_norm_bias,
        projection,
        pair_norm_eps,
        "head_last",
        pair_precision,
        prepared_dtype=dtype,
    )
    if transpose_pair:
        pair_logits = pair_logits.transpose(-3, -2)
    result = _run_dense_forward(
        msa,
        msa_norm_weight,
        msa_norm_bias,
        pair_logits,
        pair_mask,
        value,
        gate,
        output,
        num_heads,
        msa_norm_eps,
        msa_precision,
        native_matmul_state,
        mask_value,
        additive_mask,
        mask_in_projection_dtype,
    )
    return result, pair_logits, bank, prepared_pair


def _projection_shapes(msa: Tensor, pair: Tensor, width: int, num_heads: int) -> tuple[tuple[int, int], ...]:
    channels = msa.shape[-1]
    return (width, channels), (width, channels), (num_heads, pair.shape[-1]), (channels, width)


def _live(msa: Tensor, width: int) -> int:
    return torch.sym_min(1, msa.numel()) * torch.sym_min(1, width)


def _projection_copies(weights, dtype, pack_logits_weight):
    return tuple(weight.dtype != dtype or (index == 2 and pack_logits_weight) for index, weight in enumerate(weights))


@_pair_weighted_average_dense_projected_forward.register_fake
def _pair_weighted_average_dense_projected_forward_fake(
    operands,
    pair_mask,
    num_heads,
    msa_norm_eps,
    pair_norm_eps,
    pair_precision,
    msa_precision,
    native_matmul_state,
    dtype,
    save_prepared_pair,
    pack_logits_weight,
    transpose_pair,
    mask_value,
    additive_mask,
    mask_in_projection_dtype,
):
    msa, pair = operands[:2]
    active = _live(msa, operands[6].shape[0])
    weights = operands[6:]
    copies_needed = _projection_copies(weights, dtype, pack_logits_weight)
    bank_size = sum(value.numel() for value, copy in zip(weights, copies_needed, strict=True) if copy)
    pair_logits = empty_contiguous(
        (active * pair.shape[0], *pair.shape[1:-1], num_heads), device=pair.device, dtype=dtype
    )
    if transpose_pair:
        pair_logits = pair_logits.transpose(-3, -2)
    return (
        empty_contiguous(msa.shape, device=msa.device, dtype=dtype),
        pair_logits,
        torch.empty(active * bank_size, device=msa.device, dtype=dtype),
        (
            torch.empty(compact_shape(pair.shape, active), device=pair.device, dtype=pair.dtype)
            if save_prepared_pair
            else None
        ),
    )


def _gradient_shapes(operands, width, num_heads):
    msa, pair = operands[:2]
    return (*(value.shape for value in operands[:6]), *_projection_shapes(msa, pair, width, num_heads))


@torch.library.custom_op(
    "oops::_pair_weighted_average_dense_projected_backward",
    mutates_args=(),
    device_types="cuda",
    schema=(
        f"(Tensor upstream, Tensor?[] operands, Tensor? pair_mask, Tensor pair_logits, "
        f"Tensor bank, SymInt width, {_PARAMETERS}, "
        "ScalarType[] dtypes, bool[] needs, bool transpose_pair, float mask_value, bool additive_mask, "
        "bool mask_in_projection_dtype) -> Tensor?[]"
    ),
)
def _pair_weighted_average_dense_projected_backward(
    upstream,
    operands,
    pair_mask,
    pair_logits,
    bank,
    width,
    num_heads,
    msa_norm_eps,
    pair_norm_eps,
    pair_precision,
    msa_precision,
    native_matmul_state,
    dtypes,
    needs,
    transpose_pair,
    mask_value,
    additive_mask,
    mask_in_projection_dtype,
):
    msa, pair, msa_norm_weight, msa_norm_bias, pair_norm_weight, pair_norm_bias, *weights = operands
    _require_pair_weighted_average_native_matmul_state(native_matmul_state)
    if not msa.numel() or not width:
        return [
            torch.zeros((1,) * len(shape), device=msa.device, dtype=dtype) if need else None
            for shape, dtype, need in zip(_gradient_shapes(operands, width, num_heads), dtypes, needs, strict=True)
        ]
    value, gate, projection, output = _restore_projections(
        weights, bank, _projection_shapes(msa, pair, width, num_heads)
    )
    pair_needs = needs[1], needs[4], needs[5], needs[8]
    dx, dmw, dmb, dl, dv, dg, dout = _run_dense_backward(
        upstream,
        msa,
        msa_norm_weight,
        msa_norm_bias,
        pair_logits,
        pair_mask,
        value,
        gate,
        output,
        num_heads,
        msa_norm_eps,
        native_matmul_state,
        needs[0],
        needs[2],
        needs[3],
        any(pair_needs),
        needs[6],
        needs[7],
        needs[9],
        mask_value,
        additive_mask,
        mask_in_projection_dtype,
        transpose_logits_gradient=transpose_pair,
    )
    if dl is None:
        dp = dpw = dpb = dproj = None
    elif not pair.numel():
        dp, dpw, dpb, dproj = (
            torch.zeros(value.shape, device=value.device, dtype=value.dtype) if need else None
            for value, need in zip((pair, pair_norm_weight, pair_norm_bias, projection), pair_needs, strict=True)
        )
    else:
        dp, dpw, dpb, dproj = norm_projection_backward(
            dl,
            pair,
            pair_norm_weight,
            pair_norm_bias,
            projection,
            pair_norm_eps,
            "head_last",
            pair_precision,
            pair_needs,
            prepared_dtype=projection.dtype,
        )
    grads = (dx, dp, dmw, dmb, dpw, dpb, dv, dg, dproj, dout)
    return [
        value if value is None or value.dtype == dtype else value.to(dtype)
        for value, dtype in zip(grads, dtypes, strict=True)
    ]


@_pair_weighted_average_dense_projected_backward.register_fake
def _pair_weighted_average_dense_projected_backward_fake(
    upstream,
    operands,
    pair_mask,
    pair_logits,
    bank,
    width,
    num_heads,
    msa_norm_eps,
    pair_norm_eps,
    pair_precision,
    msa_precision,
    native_matmul_state,
    dtypes,
    needs,
    transpose_pair,
    mask_value,
    additive_mask,
    mask_in_projection_dtype,
):
    msa = operands[0]
    active = _live(msa, width)
    return [
        torch.empty(compact_shape(shape, active), device=msa.device, dtype=dtype) if need else None
        for shape, dtype, need in zip(_gradient_shapes(operands, width, num_heads), dtypes, needs, strict=True)
    ]


def _shape_only(value):
    return torch.empty((), device=value.device, dtype=value.dtype).expand(value.shape)


def _pair_weighted_average_dense_projected_setup_context(ctx, inputs, output):
    (
        operands,
        pair_mask,
        *parameters,
        dtype,
        _save_pair,
        pack_logits_weight,
        transpose_pair,
        ctx.mask_value,
        ctx.additive_mask,
        ctx.mask_in_projection_dtype,
    ) = inputs
    _, pair_logits, bank, prepared_pair = output
    auxiliaries = (pair_logits, bank) if prepared_pair is None else (pair_logits, bank, prepared_pair)
    ctx.mark_non_differentiable(*auxiliaries)
    ctx.set_materialize_grads(False)
    msa, pair, msa_norm_weight, msa_norm_bias, pair_norm_weight, pair_norm_bias, *weights = operands
    ctx.width = weights[0].shape[0]
    ctx.parameters = parameters
    ctx.transpose_pair = transpose_pair
    ctx.dtypes = [value.dtype for value in operands]
    copies_needed = _projection_copies(weights, dtype, pack_logits_weight)
    unchanged = [None if copy else value for value, copy in zip(weights, copies_needed, strict=True)]

    reads_pair = pair.requires_grad or pair_norm_weight.requires_grad or weights[2].requires_grad
    if not reads_pair:
        pair = _shape_only(pair)
    elif prepared_pair is not None:
        active = _live(msa, ctx.width)
        pair = restore_compact_view(prepared_pair, pair.shape, active)
    if not (reads_pair or pair_norm_bias.requires_grad):
        pair_norm_weight, pair_norm_bias = _shape_only(pair_norm_weight), _shape_only(pair_norm_bias)
        if unchanged[2] is not None:
            unchanged[2] = _shape_only(unchanged[2])
    ctx.save_for_backward(
        msa,
        pair,
        msa_norm_weight,
        msa_norm_bias,
        pair_norm_weight,
        pair_norm_bias,
        *unchanged,
        pair_mask,
        pair_logits,
        bank,
    )


def _pair_weighted_average_dense_projected_autograd_backward(ctx, upstream, _pair_logits_grad, _bank_grad, _pair_grad):
    if upstream is None:
        return ([None] * 10, *((None,) * 14))
    *operands, pair_mask, pair_logits, bank = ctx.saved_tensors
    needs = list(ctx.needs_input_grad[0])
    grads = _pair_weighted_average_dense_projected_backward(
        upstream,
        operands,
        pair_mask,
        pair_logits,
        bank,
        ctx.width,
        *ctx.parameters,
        ctx.dtypes,
        needs,
        ctx.transpose_pair,
        ctx.mask_value,
        ctx.additive_mask,
        ctx.mask_in_projection_dtype,
    )
    active = _live(operands[0], ctx.width)
    if not statically_known_true(active == 1):
        grads = [
            None if value is None else restore_compact_view(value, shape, active)
            for value, shape in zip(grads, _gradient_shapes(operands, ctx.width, ctx.parameters[0]), strict=True)
        ]
    return (grads, *((None,) * 14))


_pair_weighted_average_dense_projected_forward.register_autograd(
    _pair_weighted_average_dense_projected_autograd_backward,
    setup_context=_pair_weighted_average_dense_projected_setup_context,
)

_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in ("_pair_weighted_average_dense_projected_forward", "_pair_weighted_average_dense_projected_backward"):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)
